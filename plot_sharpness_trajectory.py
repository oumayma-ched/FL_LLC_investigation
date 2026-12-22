"""lambda-hat vs sharpness along training: which measure has the same shape over rounds as the
generalization gap?

Needs runs whose checkpoints were measured by llc.py WITHOUT --final-only and WITHOUT --no-sharpness
(sharpness is stored next to lambda-hat in every curve entry).

    py plot_sharpness_trajectory.py zoo_vgg_o.5 --runs fedavg_0.5_0 fedavg_0.5_1 scaffold_0.5_0 scaffold_0.5_1
    py plot_sharpness_trajectory.py zoo_vgg_o.5 --runs ... --measures hess_lmax sam_rho0.1 gauss_s0.003

Panels (2 x 3, shared x = round, one colour per run, each panel its own y-axis):
  lambda-hat | Hessian lambda_max | Hessian trace
  SAM rho=0.05 | Gaussian sigma=0.01 | generalization gap (train acc - test acc, the target)
The gap panel shows the full evaluation curve; the measure panels show the checkpoints.
Each measure panel's title gives Kendall tau with the gap over all plotted checkpoints.
"""
import argparse
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e6cd8"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

DEFAULT_MEASURES = ["hess_lmax", "hess_trace", "sam_rho0.05", "gauss_s0.01"]
LABELS = {
    "llc": r"$\hat\lambda$ (LLC)",
    "hess_lmax": r"Hessian $\lambda_{max}$",
    "hess_trace": "Hessian trace",
    "sam_rho0.01": r"SAM sharpness $\rho$=0.01",
    "sam_rho0.05": r"SAM sharpness $\rho$=0.05",
    "sam_rho0.1": r"SAM sharpness $\rho$=0.1",
    "asam_rho0.1": r"ASAM sharpness $\rho$=0.1",
    "asam_rho0.5": r"ASAM sharpness $\rho$=0.5",
    "asam_rho1": r"ASAM sharpness $\rho$=1",
    "gauss_s0.001": r"Gaussian sharpness $\sigma$=0.001",
    "gauss_s0.003": r"Gaussian sharpness $\sigma$=0.003",
    "gauss_s0.01": r"Gaussian sharpness $\sigma$=0.01",
    "gauss_s0.03": r"Gaussian sharpness $\sigma$=0.03",
    "gauss_s0.1": r"Gaussian sharpness $\sigma$=0.1",
    "weight_norm": "weight norm",
    "dist_init": "distance from init",
    "sharp_L0": "training loss (sharpness batch)",
}


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def kendall(a, b):
    s = n = 0
    for i, j in itertools.combinations(range(len(a)), 2):
        d = (a[i] - a[j]) * (b[i] - b[j])
        s += (d > 0) - (d < 0)
        n += 1
    return s / n if n else float("nan")


def value(e, key):
    return e["llc"] if key == "llc" else (e.get("sharp") or {}).get(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--measures", nargs=4, default=DEFAULT_MEASURES, metavar="M",
                    help="four sharpness keys for the other panels (default: %(default)s)")
    ap.add_argument("--include-unhealthy", action="store_true",
                    help="also plot checkpoints whose lambda-hat estimate is unhealthy")
    ap.add_argument("--out", default=None,
                    help="pdf path (default <folder>/analysis/sharpness_trajectory.pdf)")
    a = ap.parse_args()
    if len(a.runs) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} runs per figure")
    keys = ["llc"] + a.measures

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), sharex=True)
    panels = list(axes.ravel())
    measure_axes, ax_gap = panels[:5], panels[5]
    pooled = {k: [] for k in keys}
    pooled_gap = []

    for i, name in enumerate(a.runs):
        with open(os.path.join(a.folder, name + ".json")) as f:
            r = json.load(f)
        c = SERIES[i]
        cur = sorted(r["curve"], key=lambda e: e["round"])
        ax_gap.plot([e["round"] for e in cur], [e["train_acc"] - e["test_acc"] for e in cur],
                    color=c, lw=2, label=name)

        pts = [e for e in cur if e.get("llc") is not None and e.get("sharp")
               and (a.include_unhealthy or e.get("llc_healthy", True))]
        if len(pts) < 2:
            print(f"[warn] {name}: {len(pts)} checkpoint(s) with lambda-hat + sharpness; "
                  "run llc.py without --final-only / --no-sharpness")
        missing = [k for k in a.measures if pts and value(pts[0], k) is None]
        if missing:
            raise SystemExit(f"{name}: unknown sharpness key(s) {missing}; "
                             f"available: {sorted(pts[0]['sharp'])}")
        x = [e["round"] for e in pts]
        for ax, k in zip(measure_axes, keys):
            y = [value(e, k) for e in pts]
            ax.plot(x, y, color=c, lw=2)
            ax.scatter(x, y, s=36, color=c, edgecolors="white", linewidths=1.5, zorder=3)
            pooled[k] += y
        pooled_gap += [e["train_acc"] - e["test_acc"] for e in pts]

    for ax, k in zip(measure_axes, keys):
        t = kendall(pooled[k], pooled_gap)
        ax.set_title(f"{LABELS.get(k, k)}   " + r"$\tau_{gap}$" + f" = {t:+.2f}",
                     fontsize=10, color=INK)
    ax_gap.set_title("Generalization gap (train acc - test acc)", fontsize=10, color=INK)
    for ax in panels:
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("round", color=INK2)
    axes[0, 0].axhline(0, color=INK2, lw=0.8)

    fig.legend(*ax_gap.get_legend_handles_labels(), loc="upper center", ncol=len(a.runs),
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.01))
    note = ("checkpoints with a healthy lambda-hat only" if not a.include_unhealthy
            else "all checkpoints (incl. unhealthy lambda-hat)")
    fig.text(0.99, -0.01, f"{note}; " + r"$\tau_{gap}$" +
             f" = Kendall tau with the gap over the {len(pooled_gap)} plotted checkpoints",
             ha="right", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    out = a.out or os.path.join(a.folder, "analysis", "sharpness_trajectory.pdf")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
