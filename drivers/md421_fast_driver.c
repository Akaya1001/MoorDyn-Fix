#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* MoorDyn Fortran ISO_C_BINDING signatures (double precision build) */
extern void MD_C_Init(
    const int *InputFilePassed_C,
    const char **InputFileString_C,
    const int *InputFileStringLength_C,
    const double *DT_C,
    const float *G_C,
    const float *RHO_C,
    const float *DEPTH_C,
    const float *PtfmInit_C,
    const int *InterpOrder_C,
    int *NumChannels_C,
    char *OutputChannelNames_C,
    char *OutputChannelUnits_C,
    int *ErrStat_C,
    char *ErrMsg_C
);

extern void MD_C_UpdateStates(
    const double *Time_C,
    const double *TimeNext_C,
    const float *POSITIONS_C,
    const float *VELOCITIES_C,
    const float *ACCELERATIONS_C,
    int *ErrStat_C,
    char *ErrMsg_C
);

extern void MD_C_CalcOutput(
    const double *Time_C,
    const float *POSITIONS_C,
    const float *VELOCITIES_C,
    const float *ACCELERATIONS_C,
    float *FORCES_C,
    float *OUTPUTS_C,
    int *ErrStat_C,
    char *ErrMsg_C
);

extern void MD_C_End(
    int *ErrStat_C,
    char *ErrMsg_C
);

static int suppress_stdout_begin(int quiet) {
    if (!quiet) return -1;
    fflush(stdout);
    int saved = dup(STDOUT_FILENO);
    if (saved < 0) return -1;
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull < 0) {
        close(saved);
        return -1;
    }
    dup2(devnull, STDOUT_FILENO);
    close(devnull);
    return saved;
}

static void suppress_stdout_end(int saved) {
    if (saved < 0) return;
    fflush(stdout);
    dup2(saved, STDOUT_FILENO);
    close(saved);
}

/*
 * Run a full decoupled MoorDyn simulation entirely in C.
 *
 * Parameters:
 *   md_input_null_sep : lines of MoorDyn input joined by '\0'
 *   input_len         : byte length of md_input_null_sep
 *   dt                : coupling time step [s] (e.g. 0.05)
 *   g, rho, depth     : environment constants (9.81, 1025.0, 200.0)
 *   ptfm_init         : 6 floats [x, y, z, roll_rad, pitch_rad, yaw_rad]
 *   interp_order      : 1 (linear) or 2 (quadratic)
 *   n_steps           : number of trajectory samples
 *   pos, vel, acc     : n_steps x 6 row-major float arrays (rotations in rad)
 *   n_ramp            : steps to linearly ramp from ptfm_init to pos[0]
 *   n_hold            : steps to hold at pos[0] after ramp
 *   max_chans         : stride of out_outputs (>= actual NumChannels)
 *   out_outputs       : n_steps x max_chans float buffer
 *   out_forces        : optional n_steps x 6 float buffer (or NULL)
 *   out_num_chans     : actual NumChannels returned by MD_C_Init
 *   out_chan_names    : buffer >= 100000 bytes (or NULL)
 *   err_msg           : buffer >= 1025 bytes
 *   quiet             : if non-zero, suppress NWTC stdout during init/end
 *
 * Returns 0 on success, non-zero ErrStat on failure.
 */
int md_run_trajectory(
    const char *md_input_null_sep,
    int input_len,
    double dt,
    float g,
    float rho,
    float depth,
    const float *ptfm_init,
    int interp_order,
    int n_steps,
    const float *pos,
    const float *vel,
    const float *acc,
    int n_ramp,
    int n_hold,
    int max_chans,
    float *out_outputs,
    float *out_forces,
    int *out_num_chans,
    char *out_chan_names,
    char *err_msg,
    int quiet
) {
    if (n_steps < 2 || !md_input_null_sep || !pos || !vel || !acc || !out_outputs) {
        if (err_msg) snprintf(err_msg, 1025, "Invalid arguments to md_run_trajectory");
        return -1;
    }

    char *chan_names = (char *)calloc(100001, 1);
    char *chan_units = (char *)calloc(100001, 1);
    if (!chan_names || !chan_units) {
        free(chan_names);
        free(chan_units);
        if (err_msg) snprintf(err_msg, 1025, "Memory allocation failure");
        return -2;
    }

    int err_stat = 0;
    char local_err[1025];
    memset(local_err, 0, sizeof(local_err));

    int num_chans = 0;
    int saved_fd = suppress_stdout_begin(quiet);
    int input_file_passed = 1;
    MD_C_Init(
        &input_file_passed,
        &md_input_null_sep,
        &input_len,
        &dt,
        &g,
        &rho,
        &depth,
        ptfm_init,
        &interp_order,
        &num_chans,
        chan_names,
        chan_units,
        &err_stat,
        local_err
    );
    suppress_stdout_end(saved_fd);

    if (out_num_chans) *out_num_chans = num_chans;
    if (out_chan_names) {
        memcpy(out_chan_names, chan_names, 100000);
        out_chan_names[100000] = '\0';
    }
    free(chan_names);
    free(chan_units);

    if (err_stat >= 4) {
        if (err_msg) memcpy(err_msg, local_err, 1025);
        int end_err = 0;
        char end_msg[1025];
        saved_fd = suppress_stdout_begin(quiet);
        MD_C_End(&end_err, end_msg);
        suppress_stdout_end(saved_fd);
        return err_stat;
    }

    if (num_chans > max_chans) {
        if (err_msg) snprintf(err_msg, 1025, "num_chans (%d) > max_chans (%d)", num_chans, max_chans);
        int end_err = 0;
        char end_msg[1025];
        saved_fd = suppress_stdout_begin(quiet);
        MD_C_End(&end_err, end_msg);
        suppress_stdout_end(saved_fd);
        return -3;
    }

    float p_cur[6], v_cur[6], a_cur[6], forces_tmp[6];
    double t_cur = 0.0, t_next = 0.0;
    long step_global = 0;

    /* Warmup ramp from ptfm_init -> pos[0] */
    if (n_ramp > 0) {
        float ramp_vel[6];
        double ramp_dur = (double)n_ramp * dt;
        for (int j = 0; j < 6; ++j) {
            ramp_vel[j] = (pos[j] - ptfm_init[j]) / (float)ramp_dur;
            a_cur[j] = 0.0f;
        }
        for (int s = 1; s <= n_ramp; ++s) {
            float alpha = (float)s / (float)n_ramp;
            for (int j = 0; j < 6; ++j) {
                p_cur[j] = ptfm_init[j] + alpha * (pos[j] - ptfm_init[j]);
                v_cur[j] = (s < n_ramp) ? ramp_vel[j] : 0.0f;
            }
            t_cur = (double)step_global * dt;
            t_next = (double)(step_global + 1) * dt;
            MD_C_UpdateStates(&t_cur, &t_next, p_cur, v_cur, a_cur, &err_stat, local_err);
            if (err_stat >= 4) goto fail;
            step_global++;
        }
    }

    /* Warmup hold at pos[0] */
    if (n_hold > 0) {
        for (int j = 0; j < 6; ++j) {
            p_cur[j] = pos[j];
            v_cur[j] = 0.0f;
            a_cur[j] = 0.0f;
        }
        for (int s = 0; s < n_hold; ++s) {
            t_cur = (double)step_global * dt;
            t_next = (double)(step_global + 1) * dt;
            MD_C_UpdateStates(&t_cur, &t_next, p_cur, v_cur, a_cur, &err_stat, local_err);
            if (err_stat >= 4) goto fail;
            step_global++;
        }
    }

    /* Evaluate t=0 of trajectory */
    t_cur = (double)step_global * dt;
    MD_C_CalcOutput(
        &t_cur,
        &pos[0],
        &vel[0],
        &acc[0],
        forces_tmp,
        &out_outputs[0],
        &err_stat,
        local_err
    );
    if (err_stat >= 4) goto fail;
    if (out_forces) memcpy(&out_forces[0], forces_tmp, 6 * sizeof(float));

    /* Main trajectory time loop */
    for (int i = 0; i < n_steps - 1; ++i) {
        t_cur = (double)step_global * dt;
        t_next = (double)(step_global + 1) * dt;
        const float *p_next = &pos[(size_t)(i + 1) * 6];
        const float *v_next = &vel[(size_t)(i + 1) * 6];
        const float *a_next = &acc[(size_t)(i + 1) * 6];

        MD_C_UpdateStates(&t_cur, &t_next, p_next, v_next, a_next, &err_stat, local_err);
        if (err_stat >= 4) goto fail;

        MD_C_CalcOutput(
            &t_next,
            p_next,
            v_next,
            a_next,
            forces_tmp,
            &out_outputs[(size_t)(i + 1) * (size_t)max_chans],
            &err_stat,
            local_err
        );
        if (err_stat >= 4) goto fail;
        if (out_forces) memcpy(&out_forces[(size_t)(i + 1) * 6], forces_tmp, 6 * sizeof(float));

        step_global++;
    }

    {
        int end_err = 0;
        char end_msg[1025];
        saved_fd = suppress_stdout_begin(quiet);
        MD_C_End(&end_err, end_msg);
        suppress_stdout_end(saved_fd);
    }
    if (err_msg) err_msg[0] = '\0';
    return 0;

fail:
    if (err_msg) memcpy(err_msg, local_err, 1025);
    {
        int end_err = 0;
        char end_msg[1025];
        saved_fd = suppress_stdout_begin(quiet);
        MD_C_End(&end_err, end_msg);
        suppress_stdout_end(saved_fd);
    }
    return err_stat;
}
