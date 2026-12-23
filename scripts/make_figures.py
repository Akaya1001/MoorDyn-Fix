"""Figures of the manuscript (vector PDF in figures/)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.signal import welch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moordyn_fix.clearance import stored_sweep_std  # noqa: E402
from moordyn_fix.paths import FIG_DIR, RESULTS_DIR  # noqa: E402
from moordyn_fix.results import load_campaign, select, value  # noqa: E402

COL = {"mdf421": "#E08E0B", "mdc": "#C0392B", "contbed": "#009E73", "feam": "#1F3F77", "graded": "#4A9BD4",
       "closed_form": "#111827", "taut": "#64748B"}
MARK = {"mdf421": "s", "mdc": "^", "contbed": "D", "feam": "P", "graded": "o", "closed_form": "_"}
NAME = {"mdf421": "MoorDyn-F v4.2.1", "mdc": "MoorDyn-C v2.7.2", "contbed": "ContBed", "feam": "FEAMooring",
        "graded": "Three-zone", "closed_form": "Closed form"}
SLACK = ["S1", "S2", "S3", "S4", "S5", "V1", "V2"]


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
        "font.size": 8.4, "axes.titlesize": 8.6, "axes.labelsize": 8.3,
        "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "legend.fontsize": 6.8, "axes.linewidth": 0.7,
        "grid.linewidth": 0.45, "grid.alpha": 0.35, "axes.grid": True, "axes.axisbelow": True,
        "lines.linewidth": 1.3, "pdf.fonttype": 42, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", fontweight="bold", pad=4)


def save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print("wrote", FIG_DIR / name)


def schematic(ax: plt.Axes) -> None:
    ax.set(xlim=(-0.1, 9.9), ylim=(-0.75, 3.1))
    ax.axis("off")
    title(ax, "(a) Seabed contact formulations")
    node = np.array([[0.2, 0.03], [1.1, 0.03], [1.9, 0.30], [2.25, 1.35], [2.4, 2.35]])
    for x0, head, foot, key in ((0.0, "Finite element", "along the element", "feam"),
                                (3.45, "Stock MoorDyn", r"switch at $z_i=-h_\mathrm{d}$", "mdc"),
                                (6.9, "ContBed", r"ramp over $H_{\mathrm{r},i}$", "contbed")):
        ax.add_patch(Rectangle((x0, -0.6), 2.9, 0.6, facecolor="#E2E8F0"))
        ax.plot([x0, x0 + 2.9], [0, 0], color="#334155", lw=1.0)
        ax.text(x0 + 1.45, 2.85, head, ha="center", fontsize=7.2, fontweight="bold")
        ax.text(x0 + 1.45, -0.33, foot, ha="center", va="center", fontsize=6.4)
        if key == "feam":
            xs = np.linspace(1.25, 2.4, 50)
            ax.plot(x0 + np.r_[0.15, xs], np.r_[0.03, 0.03 + 2.3 * ((xs - 1.25) / 1.15) ** 2.2], color=COL[key], lw=2)
            continue
        if key == "contbed":
            ax.add_patch(Rectangle((x0 + 1.62, -0.1), 0.56, 0.9, facecolor=COL[key], alpha=0.2, lw=0))
        ax.plot(x0 + node[:, 0], node[:, 1], color=COL[key], lw=1.4)
        ax.scatter(x0 + node[:, 0], node[:, 1], s=17, color=COL[key], zorder=4)
        ax.annotate("", xy=(x0 + 1.9, -0.12), xytext=(x0 + 1.9, 0.72), arrowprops={"arrowstyle": "<->", "lw": 0.9})


def fig_mechanism() -> None:
    d = np.load(RESULTS_DIR / "timeseries_S2.npz")
    t0 = 1020.0
    m = (d["time_s"] >= t0) & (d["time_s"] <= t0 + 60.0)
    t = d["time_s"][m] - t0
    fig = plt.figure(figsize=(7.15, 6.0))
    gs = GridSpec(4, 2, figure=fig, width_ratios=[1.3, 1.0], height_ratios=[1.15, 0.55, 0.95, 1.25],
                  hspace=0.42, wspace=0.27, left=0.085, right=0.985, top=0.955, bottom=0.075)
    schematic(fig.add_subplot(gs[0, 0]))
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t, d["z_fair_m"][m] - d["z_fair_m"].mean(), color="#334155", lw=1.1)
    ax.axhline(0.0, color="#94A3B8", lw=0.6)
    ax.set(xlim=(0, 60), ylabel=r"$\Delta z$ (m)")
    ax.tick_params(labelbottom=False)
    title(ax, "(b) Fairlead motion and node reaction")
    ax = fig.add_subplot(gs[2, 0])
    for key, col, lab in (("mdc_N40", "mdc", "stock"), ("contbed_N40", "contbed", "ContBed")):
        ax.plot(t, d[f"{key}_node_bz_kn"][m], color=COL[col], lw=1.1, label=lab)
    ax.set(xlim=(0, 60), ylabel=r"$B_{z}$ (kN)")
    ax.tick_params(labelbottom=False)
    ax.legend(ncol=2, loc="upper right", borderaxespad=0.0)
    ax = fig.add_subplot(gs[3, 0])
    series = [("mdc_N40", "mdc", "-", 1.0, "stock $N=40$"), ("mdc_N41", "mdc", ":", 1.2, "stock $N=41$"),
              ("feam_N40", "feam", "-", 1.3, "FEAMooring"), ("contbed_N40", "contbed", "-", 1.2, "ContBed $N=40$"),
              ("closed_form", "closed_form", "--", 0.9, "closed form")]
    for key, col, ls, lw, lab in series:
        ax.plot(t, d[f"{key}_ten_kn"][m], color=COL[col], ls=ls, lw=lw, label=lab)
    lo = min(float(d["mdc_N40_ten_kn"][m].min()), 700.0)
    ax.set(xlim=(0, 60), xlabel="Time (s)", ylabel=r"$T_\mathrm{fair}$ (kN)", ylim=(lo - 190, None))
    ax.legend(ncol=3, loc="lower left", columnspacing=1.0, handlelength=1.8, borderaxespad=0.2)
    title(ax, "(c) Fairlead tension")
    ax = fig.add_subplot(gs[:, 1])
    if "graded_0p5_ten_kn" in d:
        series.insert(2, ("graded_0p5", "graded", "-", 1.2, r"three-zone, 0.5 m"))
    elif "graded_1p0_ten_kn" in d:
        series.insert(2, ("graded_1p0", "graded", "-", 1.2, r"three-zone, 1.0 m"))
    for key, col, ls, lw, lab in series:
        x = d[f"{key}_ten_kn"].astype(float)
        f, s = welch(x - x.mean(), fs=1.0 / float(d["dt"][0]), nperseg=4096)
        k = (f >= 0.015) & (f <= 5.0)
        ax.loglog(f[k], s[k], color=COL[col], ls=ls, lw=lw, label=lab)
    ax.axvline(2.0, color="#94A3B8", lw=0.8)
    ax.text(1.9, 2.5e5, "input low-pass", fontsize=6.4, color="#475569", ha="right", va="center")
    ax.set(xlim=(0.015, 5.0), ylim=(1e-7, 1e6), xlabel="Frequency (Hz)", ylabel=r"$S_{TT}$ (kN$^2$ Hz$^{-1}$)")
    ax.legend(loc="lower left")
    title(ax, "(d) Tension spectrum over 3600 s")
    save(fig, "fig01_mechanism_timeseries.pdf")


def fig_phase(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.95))
    fig.subplots_adjust(left=0.068, right=0.99, top=0.9, bottom=0.31, wspace=0.36)
    ref = value(df, "S2", "closed_form")
    feam = select(df, "S2", "feam", n=[20, 38, 39, 40, 41, 42, 60, 80])
    handles = []
    for ax, col in ((axes[0], "DEL_kn"), (axes[1], "T_mean_kn")):
        for s in ("mdf421", "mdc", "contbed"):
            r = select(df, "S2", s, n=list(range(34, 47)))
            h, = ax.plot(r["n"], r[col], color=COL[s], marker=MARK[s], ms=3.6, ls="-", label=NAME[s])
            handles += [h] if ax is axes[0] else []
        r = feam[feam["n"].between(34, 46)]
        h, = ax.plot(r["n"], r[col], color=COL["feam"], marker="P", ms=4, label=NAME["feam"])
        handles += [h] if ax is axes[0] else []
        ax.set_xticks(range(34, 47, 2))
        ax.set_xlabel("Segment count $N$")
    h = axes[0].axhline(ref, color=COL["closed_form"], ls="--", lw=1.0, label=NAME["closed_form"])
    axes[1].axhline(value(df, "S2", "closed_form", col="T_mean_kn"), color=COL["closed_form"], ls="--", lw=1.0)
    axes[0].set(ylabel="1 Hz DEL (kN)", ylim=(0, None))
    axes[1].set_ylabel("Mean tension (kN)")
    title(axes[0], "(a) DEL, case S2")
    title(axes[1], "(b) Mean tension, case S2")
    ax = axes[2]
    sweep = {u: stored_sweep_std(u) for u in SLACK}
    refs = {u: value(df, u, "closed_form") for u in SLACK}
    for s in ("mdf421", "mdc", "contbed"):
        r = select(df, None, s, n=list(range(34, 47)))
        r = r[r["uid"].isin(SLACK)]
        ax.scatter(r["d_node_m"] / r["uid"].map(sweep), r["DEL_kn"] / r["uid"].map(refs), s=11, color=COL[s],
                   marker=MARK[s], alpha=0.75, linewidths=0)
    ax.axhline(1.0, color=COL["closed_form"], ls="--", lw=0.9)
    ax.axvline(3.0, color="#64748B", lw=0.8)
    ax.text(3.5, 8.0, r"$3\,\sigma_s$", fontsize=7, color="#475569")
    ax.set(yscale="log", xlim=(-0.5, 25), xlabel=r"$d_\mathrm{node}/\sigma_{s}$", ylabel="DEL / closed form")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    title(ax, "(c) Seven hanging lines")
    fig.legend(handles=[*handles, h], loc="lower center", ncol=5, columnspacing=1.4)
    save(fig, "fig02_phase_versions.pdf")


def fig_sensitivity(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.5))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.945, bottom=0.085, hspace=0.42, wspace=0.25)
    ax = axes[0, 0]
    for s in ("mdc", "contbed"):
        r = select(df, "S2", s, n=[40, 80, 160, 320, 480, 640])
        ax.plot(r["n"], r["DEL_kn"], color=COL[s], marker=MARK[s], ms=4, label=NAME[s])
        band = []
        for c in (40, 80, 160, 320):
            b = select(df, "S2", s, n=list(range(c - 2, c + 3)))["DEL_kn"]
            if len(b) >= 4:
                band.append((c, b.min(), b.max()))
        if band:
            b = np.array(band)
            ax.fill_between(b[:, 0], b[:, 1], b[:, 2], color=COL[s], alpha=0.18, lw=0, label=r"range $N_0\pm 2$")
    r = select(df, "S2", "feam", n=[20, 40, 60, 80])
    ax.plot(r["n"], r["DEL_kn"], color=COL["feam"], marker="P", ms=4.4, label=NAME["feam"])
    r = df[(df["uid"] == "S2") & (df["solver"] == "graded")].sort_values("dl_td")
    ax.plot(r["length_m"] / r["dl_td"], r["DEL_kn"], color=COL["graded"], marker="o", ms=4, label=r"Three-zone, $L/\Delta L_\mathrm{td}$")
    ax.axhline(value(df, "S2", "closed_form"), color=COL["closed_form"], ls="--", lw=1.0, label=NAME["closed_form"])
    ax.set(xscale="log", yscale="log", ylim=(5, 1500), xlabel=r"$N$ or $L/\Delta L_\mathrm{td}$", ylabel="1 Hz DEL (kN)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(ncol=2, loc="upper right", columnspacing=1.0, fontsize=6.4)
    title(ax, "(a) Mesh refinement, case S2")

    ax = axes[0, 1]
    for s, n, ls in (("mdc", 40, "-"), ("mdc", 41, ":"), ("mdc", 160, "--"), ("contbed", 40, "-"), ("contbed", 80, "--")):
        y = [value(df, "S2", s, n, mu=mu) for mu in (0.0, 0.3, 0.6)]
        ax.plot([0.0, 0.3, 0.6], y, color=COL[s], ls=ls, marker=MARK[s], ms=4,
                label=f"{'stock' if s == 'mdc' else 'ContBed'} $N={n}$")
    ax.set(xticks=[0, 0.3, 0.6], xlabel=r"Friction coefficient $\mu$", ylabel="1 Hz DEL (kN)", ylim=(0, None))
    ax.legend(ncol=2)
    title(ax, "(b) Seabed friction, case S2")

    ax = axes[1, 0]
    for s, n, ls in (("mdc", 40, "-"), ("mdc", 41, ":"), ("contbed", 40, "-"), ("contbed", 41, ":")):
        z = [0.1, 0.3, 1.0, 3.0]
        ax.plot(z, [value(df, "S2", s, n, zeta=v) for v in z], color=COL[s], ls=ls, marker=MARK[s], ms=4,
                label=f"{'stock' if s == 'mdc' else 'ContBed'} $N={n}$")
    ax.set(xscale="log", yscale="log", xticks=[0.1, 0.3, 1.0, 3.0], ylim=(5, 900),
           xlabel=r"Axial damping ratio $\zeta_\mathrm{ax}$", ylabel="1 Hz DEL (kN)")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_minor_formatter(mticker.NullFormatter())
    ax.legend(ncol=2, loc="upper right")
    title(ax, "(c) Axial damping, case S2")

    ax = axes[1, 1]
    for uid, n, ls in (("S1", 41, "-"), ("S2", 41, "--"), ("V1", 40, ":")):
        for s, subs in (("mdc", (1, 2, 5, 10, 25, 50)), ("mdf421", (1, 2, 5, 10))):
            y = [value(df, uid, s, n, n_sub=k) / value(df, uid, "closed_form") for k in subs]
            ax.plot([50.0 / k for k in subs], y, color=COL[s], ls=ls, marker=MARK[s], ms=3.8,
                    label=f"{'MoorDyn-C' if s == 'mdc' else 'MoorDyn-F'}, {uid}")
    ax.axhline(1.0, color=COL["closed_form"], ls="--", lw=0.9)
    ax.set(xscale="log", xticks=[1, 2, 5, 10, 25, 50], ylim=(0, 1.35), xlabel="Coupling step (ms)", ylabel="DEL / closed form")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.legend(ncol=2, loc="lower left")
    title(ax, "(d) Coupling step, no node in band")
    save(fig, "fig03_convergence_physics.pdf")


def fig_sample(df: pd.DataFrame) -> None:
    p = df[(df["block"] == "sample") | df["uid"].str.match(r"P\d\d")]
    p = p[p["uid"].str.match(r"P\d\d")]
    slack = sorted(p.loc[p["stratum"] == "vslack", "uid"].unique())
    taut = sorted(p.loc[p["stratum"] == "taut", "uid"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.2))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.92, bottom=0.145, wspace=0.27)
    ref = {u: value(p, u, "feam") for u in slack + taut}
    cf = {u: value(p, u, "closed_form") for u in slack}
    ref = {u: (v if np.isfinite(v) else cf.get(u, np.nan)) for u, v in ref.items()}
    sweep = {u: stored_sweep_std(u) for u in slack}
    d_node = {u: float(p.loc[(p["uid"] == u) & (p["n"] == 40) & (p["solver"] == "mdc"), "d_node_m"].iloc[0]) for u in slack}
    x = {u: d_node[u] / sweep[u] for u in slack}
    ax = axes[0]
    for s, n, lab in (("mdc", 40, "stock $N=40$"), ("contbed", 40, "ContBed $N=40$"), ("contbed", 80, "ContBed $N=80$")):
        ax.scatter(list(x.values()), [value(p, u, s, n) / ref[u] for u in x], s=17, marker=MARK[s], color=COL[s],
                   facecolors="none" if n == 80 else COL[s], linewidths=0.8, alpha=0.85, label=lab)
    ax.axhline(1.0, color=COL["closed_form"], ls="--", lw=0.9)
    ax.axvline(3.0, color="#64748B", lw=0.8)
    ax.text(3.3, 11.0, r"$3\,\sigma_s$", fontsize=7, color="#475569")
    ax.set(yscale="log", ylim=(0.6, 20), xlabel=r"$d_\mathrm{node}/\sigma_{s}$ at $N=40$", ylabel="DEL / finite element")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="upper right")
    title(ax, "(a) 40 hanging lines")
    ax = axes[1]
    lim = (1e-5, 3e2)
    ax.plot(lim, lim, color="#94A3B8", lw=0.8)
    ax.axhline(1.0, color="#64748B", ls=":", lw=0.9)
    ax.axvline(1.0, color="#64748B", ls=":", lw=0.9)
    c = "DFF10_D_25yr"
    for group, fc, mk, s, lab in ((slack, COL["mdc"], "^", "mdc", "hanging, stock"), (slack, COL["contbed"], "D", "contbed", "hanging, ContBed"),
                                  (taut, "none", "o", "mdc", "taut, stock")):
        xs = [value(p, u, "feam", col=c) for u in group]
        ax.scatter(xs, [value(p, u, s, col=c) for u in group], s=17, marker=mk, facecolors=fc,
                   edgecolors=COL["taut"] if fc == "none" else fc, linewidths=1.0, alpha=0.85, label=lab)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=r"DFF · $D_{25}$, finite element",
           ylabel=r"DFF · $D_{25}$, $N=40$")
    ax.legend(loc="upper left")
    title(ax, "(b) Single-sea-state damage, 50 lines")
    save(fig, "fig04_population_dnv25.pdf")


def main() -> None:
    setup()
    df = load_campaign()
    only = sys.argv[1:] or ["1", "2", "3", "4"]
    if "1" in only:
        fig_mechanism()
    if "2" in only:
        fig_phase(df)
    if "3" in only:
        fig_sensitivity(df)
    if "4" in only:
        fig_sample(df)


if __name__ == "__main__":
    main()
