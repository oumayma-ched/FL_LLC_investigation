"""Is the LLC a better generalization measure than sharpness for federated models?

Reads the result files written by zoo.py and compares every measure on the same models:
  - LLC (lambda_hat)  fixed settings, never tuned on generalization; measured on the data of the
                      clients aggregated into the global model in the measured round
  - sharpness baselines (Hessian, SAM, ASAM, Gaussian, magnitude-aware Gaussian)
  - simple baselines (weight norm, distance from init, final train loss)

Measures with a swept setting (sigma or rho) form a "family". The best member of each family
is chosen on the selection seeds, and every number reported comes from the report seeds, so the
baselines get their best setting without that choice inflating their score.

Generalization targets ("higher = worse", so a good measure has POSITIVE tau):
  G1  in-distribution:   test error, train-test accuracy gap
  G2  unseen clients:    held-out client error, train-held-out accuracy gap
  G3  over training:     within-run tau between the measure and test / held-out error across rounds

Usage:
  py analyse_zoo.py zoo
  py analyse_zoo.py zoo --select-seeds 0 1 2 --report-seeds 3 4 --boot 2000
"""
import argparse, csv, glob, json, os, re
from collections import defaultdict
import numpy as np
from scipy.stats import kendalltau

TARGETS = {   # key: (label, function of a result file)
    "G1_test_err":    ("G1 test error",           lambda r: 1 - r["test"]["acc"]),
    "G1_gap":         ("G1 train-test gap",       lambda r: r["train"]["acc"] - r["test"]["acc"]),
    "G2_heldout_err": ("G2 held-out client error", lambda r: 1 - r["heldout"]["acc"]),
    "G2_gap":         ("G2 train-held-out gap",   lambda r: r["train"]["acc"] - r["heldout"]["acc"]),
}
CURVE_TARGETS = {
    "G3_test_err":    ("G3 test error (rounds)",     lambda c: 1 - c["test_acc"]),
    "G3_heldout_err": ("G3 held-out error (rounds)", lambda c: 1 - c["heldout_acc"]),
}
# granulated tau: vary one factor, hold the others fixed (Jiang et al., 2020)
FACTORS = {"algo": ("part", "seed"), "part": ("algo", "seed")}

# validated categorical palette (light surface), fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def family(key):
    m = re.match(r"(sam|asam|gauss|gaussmag)_", key)
    return m.group(1) if m else key


def tau(x, y, min_n=3):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan
    return float(kendalltau(x[ok], y[ok]).correlation)


# ------------------------------------------------------------------ loading
def point_measures(llc, train_loss, sharp):
    m = {"llc": llc, "train_loss": train_loss}
    m.update({k: v for k, v in sharp.items() if k != "sharp_L0"})
    return m


def health_counts(folder):
    """Per partition: models, and how many have an unhealthy final LLC estimate."""
    counts = defaultdict(lambda: defaultdict(int))
    for f in glob.glob(os.path.join(folder, "*.json")):
        with open(f) as fh:
            r = json.load(fh)
        if "llc" not in r:
            continue
        c = counts[r["partition"]]
        c["models"] += 1
        c["llc unhealthy"] += not r.get("llc_healthy", False)
    return counts


def load(folder):
    runs, skipped = [], defaultdict(list)
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        name = os.path.basename(f)[:-5]
        with open(f) as fh:
            r = json.load(fh)
        if "llc" not in r:
            skipped["no LLC (old run)"].append(name); continue
        if "sharp" not in r:
            skipped["no sharpness (old run)"].append(name); continue
        if not r.get("llc_healthy", False) or not np.isfinite(r["llc"]):
            skipped["unhealthy LLC on final model"].append(name); continue
        curve = []
        for c in r.get("curve", []):
            if c.get("llc_healthy") and "sharp" in c and np.isfinite(c["llc"]):
                curve.append(dict(m=point_measures(c["llc"], c["train_loss"], c["sharp"]),
                                  raw=c))
        runs.append(dict(
            name=name, algo=r["algo"], part=r["partition"], seed=r["seed"],
            m=point_measures(r["llc"], r["train"]["loss"], r["sharp"]),
            t={k: fn(r) for k, (_, fn) in TARGETS.items()},
            curve=curve,
        ))
    return runs, skipped


# ------------------------------------------------------------------ scoring
def score_final(runs, key, target):
    return tau([r["m"][key] for r in runs], [r["t"][target] for r in runs])


def score_curve(runs, key, target):
    """Mean over runs of the within-run tau across rounds."""
    _, fn = CURVE_TARGETS[target]
    taus = []
    for r in runs:
        pts = [p for p in r["curve"] if target != "G3_heldout_err" or "heldout_acc" in p["raw"]]
        t = tau([p["m"][key] for p in pts], [fn(p["raw"]) for p in pts], min_n=4)
        if np.isfinite(t):
            taus.append(t)
    return float(np.mean(taus)) if taus else np.nan


def select(runs, measures, target, scorer):
    """family -> member with the highest tau on these runs."""
    fams = defaultdict(list)
    for k in measures:
        fams[family(k)].append(k)
    chosen = {}
    for fam, keys in fams.items():
        scores = {k: scorer(runs, k, target) for k in keys}
        valid = {k: s for k, s in scores.items() if np.isfinite(s)}
        chosen[fam] = max(valid, key=valid.get) if valid else keys[0]
    return chosen


def granulated(runs, key, target):
    out = {}
    for factor, fixed in FACTORS.items():
        groups = defaultdict(list)
        for r in runs:
            groups[tuple(r[f] for f in fixed)].append(r)
        taus = []
        for g in groups.values():
            if len({r[factor] for r in g}) >= 2:
                t = tau([r["m"][key] for r in g], [r["t"][target] for r in g], min_n=2)
                if np.isfinite(t):
                    taus.append(t)
        out[factor] = float(np.mean(taus)) if taus else np.nan
    vals = [v for v in out.values() if np.isfinite(v)]
    out["mean"] = float(np.mean(vals)) if vals else np.nan
    return out


def boot_diff(runs, key_a, key_b, target, B, rng):
    """95% bootstrap interval (over models) of tau(a) - tau(b)."""
    xa = np.array([r["m"][key_a] for r in runs], float)
    xb = np.array([r["m"][key_b] for r in runs], float)
    y = np.array([r["t"][target] for r in runs], float)
    n, diffs = len(runs), []
    for _ in range(B):
        i = rng.integers(0, n, n)
        a, b = tau(xa[i], y[i]), tau(xb[i], y[i])
        if np.isfinite(a) and np.isfinite(b):
            diffs.append(a - b)
    if len(diffs) < B // 2:
        return (np.nan, np.nan)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return (float(lo), float(hi))


# ------------------------------------------------------------------ figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_tau_bars(table, fams, targets, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(fams))
    w = 0.8 / len(targets)
    fig, ax = plt.subplots(figsize=(max(6.5, 0.85 * len(fams)), 3.4))
    for j, t in enumerate(targets):
        vals = [table[f][t] for f in fams]
        ax.bar(x - 0.4 + w * (j + 0.5), np.nan_to_num(vals), w * 0.9, color=SERIES[j % 4],
               label=(TARGETS.get(t) or CURVE_TARGETS[t])[0], edgecolor="white", linewidth=1)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(fams, rotation=30, ha="right")
    for lab in ax.get_xticklabels():
        if lab.get_text().startswith("llc"):
            lab.set_fontweight("bold")
            lab.set_color(INK)
    ax.set_ylabel("Kendall τ (report seeds)")
    ax.set_ylim(-1, 1)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=len(targets), loc="lower center",
              bbox_to_anchor=(0.5, 1.01), labelcolor=INK2)
    ax.set_title(title, fontsize=9, color=INK, pad=26)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    algos = sorted({r["algo"] for r in runs})
    parts = sorted({r["part"] for r in runs})
    markers = ["o", "^", "s", "D"]
    targets = ["G1_gap", "G2_heldout_err"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    for ax, t in zip(axes, targets):
        for ai, a in enumerate(algos):
            for pi, p in enumerate(parts):
                sub = [r for r in runs if r["algo"] == a and r["part"] == p]
                if sub:
                    ax.scatter([r["m"]["llc"] for r in sub], [r["t"][t] for r in sub],
                               s=36, color=SERIES[ai % 4], marker=markers[pi % 4],
                               edgecolor="white", linewidth=1, label=f"{a}, α={p}")
        tv = tau([r["m"]["llc"] for r in runs], [r["t"][t] for r in runs])
        ax.set_title(f"{TARGETS[t][0]}   (τ = {tv:+.2f}, all models)", fontsize=9, color=INK)
        ax.set_xlabel(r"$\hat{\lambda}$ (final global model)")
        ax.set_ylabel(TARGETS[t][0])
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
    axes[1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1),
                   labelcolor=INK2, title="algorithm, partition", title_fontsize=7)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _param(key):
    m = re.search(r"([\d.]+(?:e-?\d+)?)$", key)
    return float(m.group(1)) if m else 0.0


def representative_measures(measures):
    """One measure per baseline family: the middle sigma/rho of each sweep."""
    fams = defaultdict(list)
    for k in measures:
        fams[family(k)].append(k)
    keys = []
    for fam in ["hess_trace", "hess_lmax", "sam", "asam", "gauss", "gaussmag",
                "weight_norm", "dist_init"]:
        if fam in fams:
            ks = sorted(fams[fam], key=_param)
            keys.append(ks[len(ks) // 2])
    return keys


def plot_llc_vs_sharpness(runs, keys, path):
    """Small multiples: lambda_hat against each baseline, across all final models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    algos = sorted({r["algo"] for r in runs})
    parts = sorted({r["part"] for r in runs})
    markers = ["o", "^", "s", "D"]
    ncol = 4
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.7 * nrow), sharex=True, squeeze=False)
    x_all = [r["m"]["llc"] for r in runs]
    for ax, key in zip(axes.flat, keys):
        for ai, a in enumerate(algos):
            for pi, p in enumerate(parts):
                sub = [r for r in runs if r["algo"] == a and r["part"] == p]
                if sub:
                    ax.scatter([r["m"]["llc"] for r in sub], [r["m"][key] for r in sub],
                               s=30, color=SERIES[ai % 4], marker=markers[pi % 4],
                               edgecolor="white", linewidth=1, label=f"{a}, α={p}")
        y_all = [r["m"][key] for r in runs]
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useOffset=False)
        ax.yaxis.get_offset_text().set(color=INK2, fontsize=7)
        ax.set_title(f"{key}   τ = {fmt(tau(x_all, y_all), 1).strip()}", fontsize=8, color=INK)
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
    for ax in axes.flat[len(keys):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\hat{\lambda}$")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, loc="upper center", ncol=min(len(l), 6),
               bbox_to_anchor=(0.5, 1.0 + 0.04 / nrow), labelcolor=INK2)
    fig.suptitle("Does λ̂ move with sharpness? (final global models, middle σ/ρ of each sweep)",
                 fontsize=9, color=INK, y=1.0 + 0.1 / nrow)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main
def fmt(v, w=7):
    return f"{v:+{w}.2f}" if np.isfinite(v) else f"{'–':>{w}}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="zoo")
    ap.add_argument("--select-seeds", nargs="+", type=int, default=None,
                    help="default: first half of the seeds found")
    ap.add_argument("--report-seeds", nargs="+", type=int, default=None,
                    help="default: the remaining seeds")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", default=None, help="output folder (default: <folder>/analysis)")
    args = ap.parse_args()
    run_analysis(args.folder, args.select_seeds, args.report_seeds, args.boot, args.out)


def run_analysis(folder, select_seeds=None, report_seeds=None, boot=1000, out=None):
    out_dir = out or os.path.join(folder, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)

    runs, skipped = load(folder)
    print(f"Usable models: {len(runs)}")
    for why, names in skipped.items():
        print(f"  skipped {len(names):>3} ({why})")

    # unhealthy estimates per partition: report them, the skipped models are not random
    counts = health_counts(folder)
    if counts:
        cols = sorted({k for c in counts.values() for k in c if k != "models"})
        print("\n=== Unhealthy final LLC estimates per partition (these models are excluded)")
        print(f"{'partition':<11}{'models':>7}" + "".join(f"{c:>18}" for c in cols))
        for part in sorted(counts):
            c = counts[part]
            print(f"{part:<11}{c['models']:>7}" + "".join(f"{c[k]:>18}" for k in cols))
    if len(runs) < 4:
        print("Not enough usable models. Rerun zoo.py with --overwrite to get the LLC and sharpness.")
        return

    seeds = sorted({r["seed"] for r in runs})
    if select_seeds is None and report_seeds is None:
        k = (len(seeds) + 1) // 2
        select_seeds, report_seeds = seeds[:k], seeds[k:]
    sel = [r for r in runs if r["seed"] in (select_seeds or [])]
    rep = [r for r in runs if r["seed"] in (report_seeds or [])]
    if not sel or not rep:
        print("\nWARNING: the selection or report seeds have no models, so the best sigma/rho is "
              "chosen and reported on the SAME models. Baseline scores are optimistic.\n"
              f"  seeds available: {sorted({r['seed'] for r in runs})}. "
              "Use e.g. --select-seeds 0 --report-seeds 1.")
        sel = rep = runs
    print(f"Selection: seeds {sorted({r['seed'] for r in sel})} ({len(sel)} models)   "
          f"Report: seeds {sorted({r['seed'] for r in rep})} ({len(rep)} models)")

    # union of measures over runs (older runs may lack some): missing = NaN
    measures = []
    for r in runs:
        measures += [k for k in r["m"] if k not in measures]
    for r in runs:
        for item in [r] + r["curve"]:
            for k in measures:
                item["m"].setdefault(k, np.nan)
    fams_order = ["llc"] + sorted({family(k) for k in measures} - {"llc"})
    summary = dict(selection_seeds=sorted({r["seed"] for r in sel}),
                   report_seeds=sorted({r["seed"] for r in rep}), targets={})

    # ---- do lambda_hat and the baselines rank the models the same way? (all models)
    x_all = [r["m"]["llc"] for r in runs]
    agreement = {k: tau(x_all, [r["m"][k] for r in runs]) for k in measures if k != "llc"}
    print(f"\n=== Agreement between lambda_hat and each measure (all {len(runs)} models)")
    print("    near +1: same ranking (llc adds little) | 0.3-0.7: related but different | near 0: unrelated")
    for k, v in agreement.items():
        print(f"{k:<20}{fmt(v)}")
    summary["llc_vs_measure_tau"] = agreement

    # ---- G1 / G2 on final models
    tau_table = defaultdict(dict)
    for target, (label, _) in TARGETS.items():
        chosen = select(sel, measures, target, score_final)
        print(f"\n=== {label}   (positive tau = measure ranks models correctly)")
        print(f"{'measure':<14}{'chosen setting':<18}{'tau':>7}{'gran:algo':>11}{'gran:part':>11}"
              f"{'gran:mean':>11}   tau(llc) - tau(measure), 95% CI")
        rows = {}
        for fam in fams_order:
            key = chosen[fam]
            t = score_final(rep, key, target)
            g = granulated(rep, key, target)
            ci = (np.nan, np.nan) if fam == "llc" else boot_diff(rep, "llc", key, target, boot, rng)
            sig = ""
            if np.isfinite(ci[0]):
                sig = "  * LLC better" if ci[0] > 0 else ("  * LLC worse" if ci[1] < 0 else "")
            ci_txt = "" if fam == "llc" else f"[{fmt(ci[0], 5)}, {fmt(ci[1], 5)}]{sig}"
            print(f"{fam:<14}{key if key != fam else '':<18}{fmt(t)}{fmt(g['algo'], 11)}"
                  f"{fmt(g['part'], 11)}{fmt(g['mean'], 11)}   {ci_txt}")
            tau_table[fam][target] = t
            rows[fam] = dict(chosen=key, tau=t, granulated=g, ci_llc_minus=ci)
        summary["targets"][target] = rows

    # ---- G3 over training rounds
    curve_table = defaultdict(dict)
    have_curves = any(len(r["curve"]) >= 4 for r in rep)
    if have_curves:
        for target, (label, _) in CURVE_TARGETS.items():
            chosen = select(sel, measures, target, score_curve)
            print(f"\n=== {label}   (mean within-run tau across rounds; confounded with training time)")
            rows = {}
            for fam in fams_order:
                key = chosen[fam]
                t = score_curve(rep, key, target)
                print(f"{fam:<14}{key if key != fam else '':<18}{fmt(t)}")
                curve_table[fam][target] = t
                rows[fam] = dict(chosen=key, tau=t)
            summary["targets"][target] = rows

    # ---- files
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(out_dir, "models.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["name", "algo", "partition", "seed"] + list(TARGETS) + measures)
        for r in runs:
            wr.writerow([r["name"], r["algo"], r["part"], r["seed"]]
                        + [r["t"][k] for k in TARGETS] + [r["m"][k] for k in measures])
    plot_tau_bars(tau_table, fams_order, list(TARGETS), os.path.join(out_dir, "tau_final.pdf"),
                  "How well each measure ranks the final global models")
    if have_curves:
        plot_tau_bars(curve_table, fams_order, list(CURVE_TARGETS),
                      os.path.join(out_dir, "tau_rounds.pdf"),
                      "How well each measure tracks generalization over training rounds")
    plot_scatter(runs, os.path.join(out_dir, "llc_scatter.pdf"))
    plot_llc_vs_sharpness(runs, representative_measures(measures),
                          os.path.join(out_dir, "llc_vs_sharpness.pdf"))
    print(f"\nSaved summary.json, models.csv and figures to {out_dir}:")
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".pdf"):
            print(f"  {f}")


if __name__ == "__main__":
    main()
