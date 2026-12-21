"""Phase 2: LLC of the frozen trained global models (Lau et al., "The Local Learning Coefficient").

  Phase 1 (zoo.py)  trains each federated model and saves the final global model w* to <run>.pt,
                    with the clients aggregated into it in the last round.
  Phase 2 (here)    loads w*, freezes it, samples around it with SGLD and measures
                        lambda_hat = n*beta * (E_SGLD[L(w)] - L(w*)),   n*beta = n / log n
                    L = loss on ALL the training clients' data (w* represents all of it; --scope
                    round uses only the clients aggregated into w*), n = their total size. Then
                    the sharpness baselines on the same w*, then the analysis (analyse_zoo.py).

The results are written into <run>.json, so SGLD settings can be changed and rerun (--overwrite)
without retraining.

Usage:
  py llc.py zoo_check
  py llc.py zoo_check --gamma 1000 --eps 1e-5 --overwrite
"""
import argparse, glob, json, math, os
import numpy as np
import torch
import torch.nn.functional as F
import zoo
from zoo import evaluate, get_vec, set_vec

# SGLD settings. Keep them fixed across models so the values are comparable.
#   clients_per_step  clients (of the aggregated ones) sampled per SGLD step; they share the batch
#   checkpoints       also measure the intermediate checkpoints (zoo.py --save-every), not only w*
LLC = dict(eps=1e-5, gamma=1000.0, steps=400, burnin=100, chains=4, batch=126,
           clients_per_step=5, checkpoints=True, scope="all")
#   scope             data the loss L is built from:
#                       all    every training client (w* is meant to represent all the data)
#                       round  only the clients aggregated into w* in that round

# Sharpness baselines, on the same w*. n = fixed subset of the pooled training data.
# sigmas / rhos are swept so the best value can be chosen later (on a separate part of the zoo).
SHARP = dict(on=True, n=2048, bs=512, power_iters=20, hutchinson=10, gauss_samples=10,
             sigmas=[1e-3, 3e-3, 1e-2, 3e-2, 1e-1],   # plain Gaussian noise
             mag_sigmas=[0.03, 0.1, 0.3, 1.0, 3.0],   # relative noise, scaled by |w|
             rhos=[0.01, 0.05, 0.1],                  # SAM worst-case radius (plain L2 ball)
             adaptive_rhos=[0.1, 0.5, 1.0],           # ASAM-style radius (scaled by |w|)
             ascent_steps=5)

#------------------------ LLC estimate (SGLD), same estimator as LLC_Check_Ruler.py
# L(w) = sum_k p_k L_k(w), p_k = n_k / n, over the clients aggregated into w*.
# Federated SGLD: one shared chain held by the server. Each step it samples clients_per_step of
# those clients (prob. p_k), each returns a minibatch gradient; their mean is an unbiased gradient
# of L. Only gradients and scalar losses leave the clients. w* itself never changes.
#
# Diagnostics (the LLC is only defined when w* is a local minimum of L):
#   grad_norm          ||grad L(w*)||; large means w* sits on a slope (lambda_hat goes negative
#                      when n*beta*||g||^2 > tr(H)/2)
#   client_grad_norms  ||grad L_k(w*)|| per client
#   grad_dissimilarity sum_k p_k ||grad L_k - grad L||^2  (client drift at w*)
#   dist               mean ||w_end - w*|| over chains (~ sqrt(d / gamma): the noise radius)
#   traces             minibatch loss at every SGLD step, per chain (should rise from L(w*) and
#                      flatten above it; falling below L(w*) means w* is not a minimum)
#   status             one per chain:
#                        ok         -
#                        nonfinite  loss became inf/nan (eps too large)
#                        drift_up   loss still rising in the second half (not at equilibrium)
#                        drift_down loss still falling in the second half (sliding downhill)
#                        below_min  mean chain loss < L(w*): w* is not a minimum, lambda_hat < 0

def _flat_grad(loss, params):
    return torch.cat([gr.reshape(-1) for gr in torch.autograd.grad(loss, params)])

def _sgld_update(model, w_star, gvec, nbeta, g, dev):
    """w <- w - eps/2 (n*beta*grad + gamma (w - w*)) + N(0, eps)."""
    eps, gamma = LLC["eps"], LLC["gamma"]
    with torch.no_grad():
        w = get_vec(model)
        noise = torch.randn(w.shape, generator=g).to(dev) * math.sqrt(eps)
        set_vec(model, w - 0.5 * eps * (nbeta * gvec + gamma * (w - w_star)) + noise)

def _chain_status(losses, L0):
    losses = np.asarray(losses, float)
    if not np.all(np.isfinite(losses)):
        return "nonfinite"
    h = len(losses) // 2
    first, second = losses[:h], losses[h:]
    tol = 3 * first.std() + 1e-12
    if losses.mean() < L0:
        return "below_min"           # SGLD found lower loss than w*: not a minimum
    if second.mean() > first.mean() + tol:
        return "drift_up"            # still climbing: not at equilibrium
    if second.mean() < first.mean() - tol:
        return "drift_down"          # still descending: sliding off w*
    return "ok"

def estimate_llc(model, clients, dev, seed):
    """lambda_hat of the frozen weights w* (the model's current weights) on the clients' data.
    The model weights are restored to w* afterwards."""
    sizes = np.array([len(Y) for _, Y in clients], float)
    p = sizes / sizes.sum()
    n = int(sizes.sum())
    nbeta = n / math.log(n)
    K = min(LLC["clients_per_step"], len(clients))
    b = max(1, LLC["batch"] // K)
    params = list(model.parameters())
    w_star = get_vec(model)                      # frozen: the chain is always pulled back here

    L0 = float(p @ np.array([evaluate(model, X, Y, dev)["loss"] for X, Y in clients]))
    G_k = [_grad(model, X, Y, dev, bs=512) for X, Y in clients]
    G = sum(pk * gk for pk, gk in zip(p, G_k))
    client_gn = [float(gk.norm()) for gk in G_k]
    dissim = float(sum(pk * (gk - G).pow(2).sum() for pk, gk in zip(p, G_k)))
    del G_k

    p_t = torch.tensor(p)
    chains, status, dists, traces = [], [], [], []
    for c in range(LLC["chains"]):
        g = torch.Generator().manual_seed(seed * 1000 + c)
        set_vec(model, w_star.clone())
        trace = []
        for t in range(LLC["steps"]):
            ks = torch.multinomial(p_t, K, replacement=True, generator=g)
            loss = 0.0
            for k in ks.tolist():
                X, Y = clients[k]
                idx = torch.randint(0, len(Y), (min(b, len(Y)),), generator=g)
                loss = loss + F.cross_entropy(model(X[idx].to(dev)), Y[idx].to(dev)) / K
            gvec = _flat_grad(loss, params)
            trace.append(loss.item())
            _sgld_update(model, w_star, gvec, nbeta, g, dev)
        losses = trace[LLC["burnin"]:]
        traces.append(trace)
        dists.append(float((get_vec(model) - w_star).norm()))
        status.append(_chain_status(losses, L0))
        chains.append(float("nan") if status[-1] == "nonfinite"
                      else float(nbeta * (np.mean(losses) - L0)))
    set_vec(model, w_star)

    llc = float(np.nanmean(chains)) if not np.all(np.isnan(chains)) else float("nan")
    healthy = all(s == "ok" for s in status) and llc >= 0
    bad = sorted({s for s in status if s != "ok"})
    return dict(llc=llc, chains=chains, healthy=healthy, status=status,
                reason=",".join(bad) if bad else ("ok" if healthy else "negative"),
                dist=float(np.mean(dists)), L0=L0, n=n, nbeta=nbeta,
                grad_norm=float(G.norm()), client_grad_norms=client_gn,
                grad_dissimilarity=dissim, traces=traces)

#------------------------ Sharpness baselines
@torch.no_grad()
def _loss(model, X, Y, dev, bs):
    tot = 0.0
    for i in range(0, len(Y), bs):
        tot += F.cross_entropy(model(X[i:i+bs].to(dev)), Y[i:i+bs].to(dev), reduction="sum").item()
    return tot / len(Y)

def _grad(model, X, Y, dev, bs):
    """Flat gradient of the mean loss over (X, Y)."""
    params = list(model.parameters())
    n = len(Y)
    out = None
    for i in range(0, n, bs):
        loss = F.cross_entropy(model(X[i:i+bs].to(dev)), Y[i:i+bs].to(dev), reduction="sum") / n
        gr = torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params)])
        out = gr if out is None else out + gr
    return out

def _hvp(model, X, Y, v, dev, bs):
    """Hessian-vector product H v of the mean loss over (X, Y), v flat."""
    params = list(model.parameters())
    n = len(Y)
    out = torch.zeros_like(v)
    for i in range(0, n, bs):
        loss = F.cross_entropy(model(X[i:i+bs].to(dev)), Y[i:i+bs].to(dev), reduction="sum") / n
        gr = torch.autograd.grad(loss, params, create_graph=True)
        gflat = torch.cat([g.reshape(-1) for g in gr])
        hv = torch.autograd.grad(gflat @ v, params)
        out += torch.cat([h.reshape(-1) for h in hv])
    return out

def sharpness_measures(model, X, Y, w_init, dev, seed):
    """All baselines at the current weights w. Weights are restored afterwards.

    hess_lmax      top Hessian eigenvalue (power iteration)
    hess_trace     Hessian trace (Hutchinson, Rademacher vectors)
    sam_rho*       max_{||e||<=rho} L(w+e) - L(w)            (projected gradient ascent)
    asam_rho*      same, with e = (|w|+0.01) * d, ||d||<=rho  (scale-aware, ASAM-style)
    gauss_s*       E_{e~N(0, s^2 I)} L(w+e) - L(w)
    gaussmag_s*    same, with e ~ N(0, s^2 (|w|+1e-3)^2)     (magnitude-aware, PAC-Bayes style)
    weight_norm    ||w||;  dist_init  ||w - w_init||
    """
    cfg, bs = SHARP, SHARP["bs"]
    g = torch.Generator().manual_seed(seed)
    w = get_vec(model)
    d = w.numel()
    L0 = _loss(model, X, Y, dev, bs)
    out = dict(sharp_L0=L0, weight_norm=w.norm().item(), dist_init=(w - w_init).norm().item())

    v = torch.randn(d, generator=g).to(dev)
    v /= v.norm()
    lmax = 0.0
    for _ in range(cfg["power_iters"]):
        hv = _hvp(model, X, Y, v, dev, bs)
        lmax = float(v @ hv)
        v = hv / (hv.norm() + 1e-12)
    out["hess_lmax"] = lmax

    tr = []
    for _ in range(cfg["hutchinson"]):
        v = (torch.randint(0, 2, (d,), generator=g) * 2 - 1).float().to(dev)
        tr.append(float(v @ _hvp(model, X, Y, v, dev, bs)))
    out["hess_trace"] = float(np.mean(tr))

    def worst_case(rho, adaptive):
        scale = (w.abs() + 0.01) if adaptive else torch.ones_like(w)
        delta = torch.zeros_like(w)
        step = 2 * rho / cfg["ascent_steps"]
        for _ in range(cfg["ascent_steps"]):
            set_vec(model, w + scale * delta)
            gd = _grad(model, X, Y, dev, bs) * scale          # gradient w.r.t. delta
            delta = delta + step * gd / (gd.norm() + 1e-12)
            nrm = delta.norm()
            if nrm > rho:
                delta = delta * (rho / nrm)
        set_vec(model, w + scale * delta)
        val = _loss(model, X, Y, dev, bs) - L0
        set_vec(model, w.clone())
        return val
    for rho in cfg["rhos"]:
        out[f"sam_rho{rho:g}"] = worst_case(rho, adaptive=False)
    for rho in cfg["adaptive_rhos"]:
        out[f"asam_rho{rho:g}"] = worst_case(rho, adaptive=True)

    for kind, sigmas in (("gauss", cfg["sigmas"]), ("gaussmag", cfg["mag_sigmas"])):
        for s in sigmas:
            vals = []
            for _ in range(cfg["gauss_samples"]):
                e = torch.randn(d, generator=g).to(dev) * s
                if kind == "gaussmag":
                    e = e * (w.abs() + 1e-3)
                set_vec(model, w + e)
                vals.append(_loss(model, X, Y, dev, bs) - L0)
            out[f"{kind}_s{s:g}"] = float(np.mean(vals))

    set_vec(model, w)
    return out

#------------------------ figure: training curve + SGLD loss traces around w*
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)

def plot_run(res, est, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curve = res.get("curve", [])
    pts = [c for c in curve if "llc" in c]
    n_ax = 3 if len(pts) > 1 else 2
    fig, axes = plt.subplots(1, n_ax, figsize=(5 * n_ax, 3.2))
    a1, a2 = axes[0], axes[-1]
    curve = [c for c in curve if "train_acc" in c]
    if curve:
        r = [c["round"] for c in curve]
        for i, (k, lab) in enumerate([("train_acc", "Train"), ("test_acc", "Test"),
                                      ("heldout_acc", "Held-out clients")]):
            a1.plot(r, [c[k] for c in curve], color=SERIES[i], lw=2, label=lab)
        a1.set_ylim(0, 1)
        a1.set_xlabel("Communication round")
        a1.set_ylabel("Accuracy")
        a1.legend(fontsize=7, frameon=False, labelcolor=INK2, ncol=3, loc="lower left",
                  bbox_to_anchor=(0, 1.0))
    a1.set_title("Phase 1: training → w*", fontsize=9, color=INK, pad=18)

    for i, tr in enumerate(est["traces"]):
        a2.plot(tr, color=SERIES[i % 4], lw=1, alpha=0.8, label=f"chain {i}")
    a2.axhline(est["L0"], color=INK, lw=1.2, ls="--", label="L(w*)")
    a2.axvline(LLC["burnin"], color=INK2, lw=0.8, ls=":")
    a2.set_xlabel("SGLD step (dotted: end of burn-in)")
    a2.set_ylabel("Minibatch loss")
    a2.legend(fontsize=7, frameon=False, labelcolor=INK2, ncol=5, loc="lower left",
              bbox_to_anchor=(0, 1.0))
    a2.set_title(f"SGLD around the final frozen w*   λ̂ = {est['llc']:.1f} ({est['reason']})",
                 fontsize=9, color=INK, pad=18)
    if n_ax == 3:
        a3 = axes[1]
        a3.plot([c["round"] for c in pts], [c["llc"] for c in pts], color=SERIES[0], lw=2,
                marker="o", ms=4, markeredgecolor="white")
        bad = [(c["round"], c["llc"]) for c in pts if not c["llc_healthy"]]
        if bad:
            a3.plot(*zip(*bad), "x", color=INK, ms=8, mew=2, ls="none", label="unhealthy")
            a3.legend(fontsize=7, frameon=False, labelcolor=INK2, loc="lower left",
                      bbox_to_anchor=(0, 1.0))
        a3.axhline(0, color=INK2, lw=0.8)
        a3.set_xlabel("Communication round (checkpoint)")
        a3.set_ylabel(r"$\hat{\lambda}$")
        a3.set_title("λ̂ of each frozen checkpoint", fontsize=9, color=INK, pad=18)
    for ax in axes:
        _style(ax)
    fig.suptitle(f"{res['algo']}, partition={res['partition']}, seed={res['seed']}",
                 fontsize=9, color=INK, y=1.08)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

#------------------------ Phase 2 on one saved run
_DATA = {}

def measure_one(json_path, dev, overwrite=False):
    with open(json_path) as f:
        res = json.load(f)
    name = os.path.basename(json_path)[:-5]
    pt = json_path[:-5] + ".pt"
    if "llc" in res and not overwrite:
        print(f"Skipping {name} (LLC already measured; --overwrite to redo)")
        return
    if not os.path.exists(pt) or "final_clients" not in res:
        print(f"Skipping {name} (no saved w*: retrain it with the current zoo.py)")
        return

    # rebuild exactly the training setup of this run
    zoo.HP.update(res["hp"])
    data_name = res.get("data", "cifar10")
    if data_name not in _DATA:
        _DATA[data_name] = zoo.data_load(data_name)
    data = _DATA[data_name]
    Xtr, Ytr = data[0], data[1]
    train_idx, _, _ = zoo.make_clients(data, res["partition"], res["seed"])
    ckpt = torch.load(pt, map_location="cpu")
    model = zoo.make_model(Xtr).to(dev)
    init = zoo.make_model(Xtr)
    init.load_state_dict(ckpt["w_init"])
    w_init = get_vec(init).to(dev)
    if SHARP["on"]:
        pooled_idx = sum(train_idx, [])
        srng = np.random.default_rng(res["seed"] + 777)
        sidx = srng.choice(len(pooled_idx), size=min(SHARP["n"], len(pooled_idx)), replace=False)
        sub = torch.tensor(pooled_idx)[sidx]
        Xsh, Ysh = Xtr[sub], Ytr[sub]

    # every saved global model, in training order; the last one is the final w*
    folder = os.path.dirname(json_path)
    star_round = res.get("w_star_round", res["hp"]["rounds"])
    targets = [(c["round"], torch.load(os.path.join(folder, c["file"]), map_location="cpu")["w"],
                c["clients"]) for c in res.get("checkpoints", [])
               if LLC["checkpoints"] and c["round"] != star_round]
    targets.append((star_round, ckpt["w_star"], ckpt["final_clients"]))   # w* last

    print(f"{name}:")
    by_round = {c["round"]: c for c in res.get("curve", [])}
    for rnd, state, clients in targets:
        # load and freeze w* = the global model of this round
        model.load_state_dict(state)
        model.eval()
        ids = range(len(train_idx)) if LLC["scope"] == "all" else clients
        agg = [(Xtr[train_idx[k]], Ytr[train_idx[k]]) for k in ids]
        seed = res["seed"] * 10000 + rnd
        est = estimate_llc(model, agg, dev, seed=seed)
        entry = by_round.setdefault(rnd, dict(round=rnd))
        entry.update(llc=est["llc"], llc_healthy=est["healthy"], llc_reason=est["reason"],
                     llc_grad_norm=est["grad_norm"], llc_dist=est["dist"], llc_n=est["n"],
                     llc_grad_dissimilarity=est["grad_dissimilarity"], llc_clients=clients,
                     llc_scope=LLC["scope"])
        sh_txt = ""
        if SHARP["on"]:
            entry["sharp"] = sharpness_measures(model, Xsh, Ysh, w_init, dev, seed=seed)
            sh_txt = (f"  H_max {entry['sharp']['hess_lmax']:.2f}"
                      f"  H_tr {entry['sharp']['hess_trace']:.1f}")
        flag = "" if est["healthy"] else f"  [unhealthy: {est['reason']}]"
        acc = f"test acc {entry['test_acc']:.3f}  " if "test_acc" in entry else ""
        print(f"  round {rnd:>4}: {acc}lambda_hat {est['llc']:.2f}{flag}")
        print(f"{'':>13}n {est['n']}  |grad| {est['grad_norm']:.3g}  grad dissimilarity "
              f"{est['grad_dissimilarity']:.3g}  dist {est['dist']:.3g}{sh_txt}")

    # w*: the top-level values used for the final-model analysis
    final = by_round[star_round]
    print(f"  w* = global model of round {star_round}")
    res["curve"] = [by_round[r] for r in sorted(by_round)]
    res.update(llc=est["llc"], llc_healthy=est["healthy"], llc_reason=est["reason"],
               llc_grad_norm=est["grad_norm"], llc_detail=est, llc_cfg=LLC)
    if SHARP["on"]:
        res["sharp"], res["sharp_cfg"] = final["sharp"], SHARP
    with open(json_path, "w") as f:
        json.dump(res, f, indent=1)
    plot_run(res, est, json_path[:-5] + "_llc.pdf")


def main():
    ap = argparse.ArgumentParser(description="Phase 2: LLC of the frozen w* saved by zoo.py")
    ap.add_argument("folder", help="output folder of zoo.py")
    ap.add_argument("--runs", nargs="+", default=None, help="run names (default: all)")
    ap.add_argument("--overwrite", action="store_true", help="remeasure runs that have an LLC")
    ap.add_argument("--eps", type=float, default=LLC["eps"])
    ap.add_argument("--gamma", type=float, default=LLC["gamma"])
    ap.add_argument("--steps", type=int, default=LLC["steps"])
    ap.add_argument("--burnin", type=int, default=LLC["burnin"])
    ap.add_argument("--chains", type=int, default=LLC["chains"])
    ap.add_argument("--batch", type=int, default=LLC["batch"])
    ap.add_argument("--clients-per-step", type=int, default=LLC["clients_per_step"])
    ap.add_argument("--scope", choices=["all", "round"], default=LLC["scope"],
                    help="all: loss on every training client's data; round: only the clients "
                         "aggregated into w*")
    ap.add_argument("--final-only", action="store_true",
                    help="measure only the final w*, not the intermediate checkpoints")
    ap.add_argument("--no-sharpness", action="store_true", help="skip the sharpness baselines")
    ap.add_argument("--sharp-n", type=int, default=SHARP["n"])
    ap.add_argument("--no-analysis", action="store_true", help="do not run analyse_zoo.py after")
    args = ap.parse_args()
    LLC.update(eps=args.eps, gamma=args.gamma, steps=args.steps, burnin=args.burnin,
               chains=args.chains, batch=args.batch, clients_per_step=args.clients_per_step,
               checkpoints=not args.final_only, scope=args.scope)
    SHARP.update(on=not args.no_sharpness, n=args.sharp_n)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(glob.glob(os.path.join(args.folder, "*.json")))
    if args.runs:
        files = [f for f in files if os.path.basename(f)[:-5] in args.runs]
    for f in files:
        measure_one(f, dev, overwrite=args.overwrite)

    if not args.no_analysis:
        print("\n" + "=" * 70 + "\nAnalysis of all results in " + args.folder + "\n" + "=" * 70)
        try:
            from analyse_zoo import run_analysis
            run_analysis(args.folder)
        except Exception as e:   # never lose the measurements because of a plotting problem
            print(f"Analysis failed ({type(e).__name__}: {e}). "
                  f"Run it separately with: py analyse_zoo.py {args.folder}")

if __name__ == "__main__":
    main()
