"""Plot accuracy and LLC (lambda-hat) over training rounds for selected runs.

Needs runs whose checkpoints were measured by llc.py (i.e. run WITHOUT --final-only).

    py plot_trajectory.py zoo_vgg --runs fedavg_0.1_1 scaffold_0.1_1
    py plot_trajectory.py zoo_vgg --runs fedavg_0.1_0 fedavg_0.1_1 scaffold_0.1_0 scaffold_0.1_1 --out traj_0.1.pdf

Panels (shared colour per run):
  (a) test accuracy (solid) and held-out-client accuracy (dashed) vs round
  (b) lambda-hat at each checkpoint vs round (hollow marker = unhealthy estimate)
  (c) training loss (pooled data of all training clients) vs round, log scale
  (d) running lambda-hat over the SGLD iterations at w* (mean over chains): has the estimate settled?
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e6cd8"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def load(folder, name):
    with open(os.path.join(folder, name + ".json")) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="pdf path (default <folder>/analysis/trajectory.pdf)")
    a = ap.parse_args()
    if len(a.runs) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} runs per figure")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    ax_acc, ax_llc, ax_fit, ax_sgld = axes.ravel()
    for i, name in enumerate(a.runs):
        r = load(a.folder, name)
        c = SERIES[i]
        cur = sorted(r["curve"], key=lambda e: e["round"])
        rounds = [e["round"] for e in cur]
        ax_acc.plot(rounds, [e["test_acc"] for e in cur], color=c, lw=2, label=name)
        ax_acc.plot(rounds, [e["heldout_acc"] for e in cur], color=c, lw=2, ls="--")
        ax_fit.plot(rounds, [e["train_loss"] for e in cur], color=c, lw=2)   # (c) training loss

        # (d) running lambda-hat over the SGLD iterations at w* (mean over chains)
        det = r.get("llc_detail") or {}
        if det.get("traces"):
            burn = (r.get("llc_cfg") or {}).get("burnin", 0)
            T = min(len(t) for t in det["traces"])
            mean_L = [sum(t[s] for t in det["traces"]) / len(det["traces"]) for s in range(T)]
            run, tot = [], 0.0
            for k, s in enumerate(range(burn, T)):
                tot += mean_L[s]
                run.append(det["nbeta"] * (tot / (k + 1) - det["L0"]))
            ax_sgld.plot(range(burn + 1, T + 1), run, color=c, lw=2)
            ax_sgld.axvline(burn, color=INK2, lw=0.8, ls=":")

        pts = [e for e in cur if e.get("llc") is not None]
        if len(pts) < 2:
            print(f"[warn] {name}: only {len(pts)} lambda-hat point(s); run llc.py without --final-only")
        if not pts:
            continue
        ok = [e.get("llc_healthy", True) for e in pts]
        x, y = [e["round"] for e in pts], [e["llc"] for e in pts]
        ax_llc.plot(x, y, color=c, lw=2)
        for xi, yi, h in zip(x, y, ok):
            kw = dict(s=50, zorder=3, edgecolors=c if not h else "white", linewidths=1.5 if not h else 2,
                      facecolors="white" if not h else c)
            ax_llc.scatter([xi], [yi], **kw)
        ws = r.get("w_star_round")
        if ws is not None:
            ax_llc.axvline(ws, color=c, lw=0.8, ls=":")

    ax_acc.set_title("(a) Accuracy (solid = test, dashed = held-out clients)", fontsize=10, color=INK)
    ax_acc.set_xlabel("round", color=INK2); ax_acc.set_ylabel("accuracy", color=INK2)
    ax_llc.set_title(r"(b) $\hat\lambda$ at checkpoints (dotted = $w^*$ round)", fontsize=10, color=INK)
    ax_llc.set_xlabel("round", color=INK2); ax_llc.set_ylabel(r"$\hat\lambda$", color=INK2)
    ax_fit.set_title("(c) Training loss (log scale)", fontsize=10, color=INK)
    ax_fit.set_xlabel("round", color=INK2); ax_fit.set_ylabel("training loss", color=INK2)
    ax_fit.set_yscale("linear")
    ax_sgld.set_title(r"(d) Running $\hat\lambda$ over SGLD iterations at $w^*$ (dotted = end of burn-in)",
                      fontsize=10, color=INK)
    ax_sgld.set_xlabel("SGLD iteration", color=INK2); ax_sgld.set_ylabel(r"running $\hat\lambda$", color=INK2)
    for ax in axes.ravel():
        style(ax)
    ax_llc.axhline(0, color=INK2, lw=0.8)
    fig.legend(*ax_acc.get_legend_handles_labels(), loc="upper center", ncol=len(a.runs),
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.01))
    fig.text(0.99, -0.01, "hollow marker = unhealthy SGLD estimate", ha="right", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    out = a.out or os.path.join(a.folder, "analysis", "trajectory.pdf")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
