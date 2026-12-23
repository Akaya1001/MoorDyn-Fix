#include "MoorDyn2.h"
#include <cmath>
#include <cstdio>
#include <cstring>

extern "C" {

/*
 * Fast thread-safe trajectory runner for MoorDyn-C v2.7.2 (both stock and ContBed).
 * Supports single uniform lines (fair_line_id = 1) as well as multi-segment graded
 * lines connected via Connect points (fair_line_id = upper segment attached to fairlead,
 * td_line_id = lower segment touching seabed, td_node_idx = probed touchdown node).
 *
 * Boundary motion: MoorDyn_Step() holds the prescribed fairlead velocity constant over one
 * coupling step (Point::updateFairlead: r = r_n + v_n * tau). If a trajectory sampled at
 * dt = 0.05 s is passed directly, the fairlead moves with a staircase velocity, and the force
 * sampled at the end of each step misses a large part of the inertial tension. This driver
 * therefore subdivides every sample interval into n_sub coupling steps on the cubic Hermite
 * interpolant of (fair_pos, fair_vel). Passing cubic-spline knot derivatives as fair_vel gives a
 * C2 path. Choose n_sub so that dt / n_sub is close to the internal step dtM (n_sub >= 25 for
 * dt = 0.05 s). Output is sampled at the original dt.
 */
int mdc2_run_trajectory(
    const char* input_filepath,
    double dt,                  /* sample interval of the trajectory [s] */
    int n_sub,                  /* coupling steps per sample interval (>= 1) */
    int n_steps,
    const double* fair_pos,     /* n_steps x 3 [X, Y, Z] in global frame [m] */
    const double* fair_vel,     /* n_steps x 3 knot derivatives [m/s] (cubic-spline derivative) */
    const double* fair_init_pos,/* 3 [X0, Y0, Z0] at static init */
    int n_ramp,
    int n_hold,
    int fair_line_id,
    int td_line_id,
    int td_node_idx,
    double* out_fair_ten_n,     /* n_steps [N] */
    double* out_td_node_z,      /* n_steps [m] (optional, may be NULL) */
    double* out_td_node_bz,     /* n_steps [N] seabed vertical reaction at td_node_idx (optional) */
    char* err_msg
) {
    if (!input_filepath || n_sub < 1 || n_steps < 2 || !fair_pos || !fair_vel || !out_fair_ten_n) {
        if (err_msg) std::snprintf(err_msg, 1024, "Invalid arguments to mdc2_run_trajectory");
        return -1;
    }

    MoorDyn sys = MoorDyn_Create(input_filepath);
    if (!sys) {
        if (err_msg) std::snprintf(err_msg, 1024, "MoorDyn_Create failed for %s", input_filepath);
        return -2;
    }
    MoorDyn_SetVerbosity(sys, MOORDYN_ERR_LEVEL);

    unsigned int ndof = 0;
    if (MoorDyn_NCoupledDOF(sys, &ndof) != MOORDYN_SUCCESS || ndof != 3) {
        if (err_msg) std::snprintf(err_msg, 1024, "Expected 3 coupled DOFs (1 Vessel/Coupled point), got %u", ndof);
        MoorDyn_Close(sys);
        return -3;
    }

    double x_cur[3] = {fair_init_pos[0], fair_init_pos[1], fair_init_pos[2]};
    double v_cur[3] = {0.0, 0.0, 0.0};
    double f_cur[3] = {0.0, 0.0, 0.0};

    int rc = MoorDyn_Init(sys, x_cur, v_cur);
    if (rc != MOORDYN_SUCCESS) {
        if (err_msg) std::snprintf(err_msg, 1024, "MoorDyn_Init failed with rc=%d", rc);
        MoorDyn_Close(sys);
        return rc;
    }

    MoorDynLine fline = MoorDyn_GetLine(sys, (unsigned int)fair_line_id);
    MoorDynLine tdline = MoorDyn_GetLine(sys, (unsigned int)td_line_id);
    if (!fline || !tdline) {
        if (err_msg) std::snprintf(err_msg, 1024, "MoorDyn_GetLine failed (fair=%d, td=%d)", fair_line_id, td_line_id);
        MoorDyn_Close(sys);
        return -4;
    }

    unsigned int n_fair_segs = 0;
    MoorDyn_GetLineN(fline, &n_fair_segs);
    unsigned int n_td_segs = 0;
    MoorDyn_GetLineN(tdline, &n_td_segs);
    unsigned int probe_idx = (td_node_idx >= 0 && (unsigned int)td_node_idx <= n_td_segs)
                             ? (unsigned int)td_node_idx : 1u;

    double t_cur = 0.0;

    /* Warmup ramp from fair_init_pos -> fair_pos[0] */
    if (n_ramp > 0) {
        double ramp_dur = (double)n_ramp * dt;
        double v_ramp[3] = {
            (fair_pos[0] - fair_init_pos[0]) / ramp_dur,
            (fair_pos[1] - fair_init_pos[1]) / ramp_dur,
            (fair_pos[2] - fair_init_pos[2]) / ramp_dur
        };
        for (int s = 0; s < n_ramp; ++s) {
            double alpha = (double)s / (double)n_ramp;
            for (int j = 0; j < 3; ++j) {
                x_cur[j] = fair_init_pos[j] + alpha * (fair_pos[j] - fair_init_pos[j]);
                v_cur[j] = v_ramp[j];
            }
            double dt_step = dt;
            rc = MoorDyn_Step(sys, x_cur, v_cur, f_cur, &t_cur, &dt_step);
            if (rc != MOORDYN_SUCCESS) {
                if (err_msg) std::snprintf(err_msg, 1024, "MoorDyn_Step failed in ramp at s=%d rc=%d", s, rc);
                MoorDyn_Close(sys);
                return rc;
            }
        }
    }

    /* Warmup hold at fair_pos[0] */
    if (n_hold > 0) {
        for (int j = 0; j < 3; ++j) {
            x_cur[j] = fair_pos[j];
            v_cur[j] = 0.0;
        }
        for (int s = 0; s < n_hold; ++s) {
            double dt_step = dt;
            rc = MoorDyn_Step(sys, x_cur, v_cur, f_cur, &t_cur, &dt_step);
            if (rc != MOORDYN_SUCCESS) {
                if (err_msg) std::snprintf(err_msg, 1024, "MoorDyn_Step failed in hold at s=%d rc=%d", s, rc);
                MoorDyn_Close(sys);
                return rc;
            }
        }
    }

    auto sample_state = [&](int idx) {
        double fvec[3] = {0.0, 0.0, 0.0};
        MoorDyn_GetLineNodeForce(fline, n_fair_segs, fvec);
        out_fair_ten_n[idx] = std::sqrt(fvec[0]*fvec[0] + fvec[1]*fvec[1] + fvec[2]*fvec[2]);
        if (out_td_node_z) {
            double pnode[3] = {0.0, 0.0, 0.0};
            MoorDyn_GetLineNodePos(tdline, probe_idx, pnode);
            out_td_node_z[idx] = pnode[2];
        }
        if (out_td_node_bz) {
            double bnode[3] = {0.0, 0.0, 0.0};
            MoorDyn_GetLineNodeSeabedForce(tdline, probe_idx, bnode);
            out_td_node_bz[idx] = bnode[2];
        }
    };

    /* Sample 0 */
    sample_state(0);

    /* Main trajectory: n_sub coupling steps per sample interval on the cubic Hermite path */
    const double h = dt / (double)n_sub;
    for (int i = 0; i < n_steps - 1; ++i) {
        const double* p0 = &fair_pos[(size_t)i * 3];
        const double* p1 = &fair_pos[(size_t)(i + 1) * 3];
        const double* m0 = &fair_vel[(size_t)i * 3];
        const double* m1 = &fair_vel[(size_t)(i + 1) * 3];
        double a[3] = {p0[0], p0[1], p0[2]};
        for (int k = 0; k < n_sub; ++k) {
            const double u = (double)(k + 1) / (double)n_sub;
            const double u2 = u * u, u3 = u2 * u;
            double b[3], v[3];
            for (int j = 0; j < 3; ++j) {
                b[j] = (k + 1 == n_sub) ? p1[j]
                     : (2.0 * u3 - 3.0 * u2 + 1.0) * p0[j] + (u3 - 2.0 * u2 + u) * dt * m0[j]
                     + (-2.0 * u3 + 3.0 * u2) * p1[j] + (u3 - u2) * dt * m1[j];
                v[j] = (b[j] - a[j]) / h;   /* continuous position across coupling steps */
            }
            double dt_step = h;
            rc = MoorDyn_Step(sys, a, v, f_cur, &t_cur, &dt_step);
            if (rc != MOORDYN_SUCCESS) {
                if (err_msg) std::snprintf(err_msg, 1024, "MoorDyn_Step failed at sample=%d sub=%d rc=%d", i, k, rc);
                MoorDyn_Close(sys);
                return rc;
            }
            for (int j = 0; j < 3; ++j) a[j] = b[j];
        }
        sample_state(i + 1);
    }

    MoorDyn_Close(sys);
    if (err_msg) err_msg[0] = '\0';
    return 0;
}

} /* extern "C" */
