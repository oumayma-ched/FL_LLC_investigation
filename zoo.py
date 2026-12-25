import argparse, json, math, os,time, itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
https://claude.com/cai/oauth/authorize?code=true&client_id=9d1c250a-e61b-44d9-88ed-5944d1962f5e&response_type=code&redirect_uri=https%3A%2F%2Fplatform.claude.com%2Foauth%2Fcode%2Fcallback&scope=org%3Acreate_api_key+user%3Aprofile+user%3Ainference+user%3Asessions%3Aclaude_code+user%3Amcp_servers+user%3Afile_upload+user%3Aplugins+user%3Aprivacy_consents%3Awrite+org%3Adesktop_config&code_challenge=vdQ8OhfhK3s_uP7g2KHLnO_J4BPwBORw-MR6YNm8TAY&code_challenge_method=S256&state=IUEjMYffevbEg3AeheFTxfDB2FKRdz0rKlWetZrYpmo
kBrlfwsYW0PXN2otUF5s4ujNizVveq9X8pwvpHdfIYtpJ7Aw#IUEjMYffevbEg3AeheFTxfDB2FKRdz0rKlWetZrYpmo
ALGORITHMS  = ["fedavg", "fedprox", "scaffold", "fedsam", "fedcg", "central"]
PARTITIONS = ["iid", "0.5", "0.1"]
PROBE_SIZE = 2000
PROBE_SEED = 12345

# Standard FL protocol (as in Bench-marking_v2 / FL-Simulator):
#   n_clients training clients; each round a random fraction active_ratio of them trains.
#   n_heldout extra clients never train: they are the unseen-client test.
#   Local SGD: lr decayed by lr_decay every round, weight decay, gradient clipping at clip.
#   model: "simplecnn" (LeNet-5, ~62K params, as in Bench-marking_v2) or "cnn" (small GroupNorm
#   CNN, needed for 8x8 digits). None = simplecnn for CIFAR-10, cnn for digits.
HP = dict(rounds=200, eval_every=10, save_every=50, w_star="best", best_by="train_acc", n_clients=100, n_heldout=10, active_ratio=0.1,
          local_epochs=10, batch_size=64, lr=0.1, lr_decay=0.998, weight_decay=0.0, clip=10.0,
          prox_mu=0.1, sam_rho=0.1, model=None, server_lr=1.0, server_momentum=0.0,
          optimizer="sgd", local_momentum=0.0, adam_betas=(0.9, 0.999), adam_eps=1e-8,
          resnet_width=8, resnet_stem="imagenet")


#--- Datasets ---
def data_load(name):
    if name.lower() == "cifar10":
        from torchvision import datasets
        tr = datasets.CIFAR10(root='./data', train=True, download=True)
        testset = datasets.CIFAR10(root='./data', train=False, download=True)
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1,3,1,1)
        std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1,3,1,1)
        prep = lambda a: (torch.tensor(a).permute(0,3,1,2).float()/255 - mean)/std
        return (prep(tr.data), torch.tensor(tr.targets, dtype=torch.long),
                prep(testset.data), torch.tensor(testset.targets, dtype=torch.long))
    if name == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        X = torch.tensor(d.images/16.0, dtype=torch.float32).unsqueeze(1)
        Y = torch.tensor(d.target, dtype=torch.long)
        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(len(X), generator=g)
        cut = (int)(0.8*len(X))
        return X[perm[:cut]], Y[perm[:cut]], X[perm[cut:]], Y[perm[cut:]]
    raise ValueError(f"Unknown dataset {name}")

def partition(Y, n_clients, part, seed, min_size=10, max_tries=1000):
    rng = np.random.default_rng(seed)
    y = Y.numpy()
    if part == "iid":
        idx  = rng.permutation(len(Y))
        return [s.tolist() for s in np.array_split(idx, n_clients)]
    alpha = float(part)
    classes = np.unique(y)
    min_size = max(1, min(min_size, len(y) // (4 * n_clients)))
    for _ in range(max_tries):
        clients = [[] for _ in range(n_clients)]
        for c in classes:
            ids = rng.permutation(np.where(y==c)[0])
            props = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(props) * len(ids)).astype(int)[:-1]
            for  k, chunk in enumerate(np.split(ids, cuts)):
                clients[k].extend(chunk.tolist())
        if min(len(c) for c in clients) >= min_size:
            return clients
    raise RuntimeError(f"could not split {len(y)} samples into {n_clients} clients with at least "
                       f"{min_size} each at alpha={alpha}; use fewer clients (--n-clients)")

def probe_indices(n_train):
    g= np.random.default_rng(PROBE_SEED)
    return g.choice(n_train, size=min(PROBE_SIZE, n_train//5), replace=False)

#-------- model 

class CNN(nn.Module):
    def __init__(self, in_ch, n_classes=10, w=16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, w, 3, padding=1),
            nn.GroupNorm(4, w),
            nn.ReLU(),
            nn.Conv2d(w, w, 3, padding=1),
            nn.GroupNorm(4, w), nn.MaxPool2d(2),
            nn.ReLU(),
            nn.Conv2d(w, 2*w, 3, padding=1),
            nn.GroupNorm(4, 2*w), nn.ReLU(),nn.AdaptiveAvgPool2d(2), nn.Flatten(),
        )
        self.fc2 = nn.Linear(2*w * 4 , n_classes)
    
    def forward(self, x):
        return self.fc2(self.body(x))

class SimpleCNN(nn.Module):
    """LeNet-5 style model used in Bench-marking_v2 (conv 6, conv 16, fc 120, fc 84)."""
    def __init__(self, in_ch, n_classes=10, img=32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        s = ((img - 4) // 2 - 4) // 2
        self.fc1 = nn.Linear(16 * s * s, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, n_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc3(F.relu(self.fc2(x)))

class VGGGN(nn.Module):
    """Bigger model: VGG-style 6 conv layers (32-32-64-64-128-128) with GroupNorm (BatchNorm
    statistics break under non-IID clients), ~0.29M params."""
    def __init__(self, in_ch, n_classes=10):
        super().__init__()
        layers, c = [], in_ch
        for w in (32, 64, 128):
            layers += [nn.Conv2d(c, w, 3, padding=1), nn.GroupNorm(8, w), nn.ReLU(),
                       nn.Conv2d(w, w, 3, padding=1), nn.GroupNorm(8, w), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c = w
        self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(2), nn.Flatten())
        self.fc = nn.Linear(128 * 4, n_classes)

    def forward(self, x):
        return self.fc(self.body(x))

def _gn(c):
    return nn.GroupNorm(2, c)            # 2 groups at every width (BatchNorm breaks on non-IID clients)

class BasicBlockGN(nn.Module):
    """ResNet v1 basic block (Haiku BlockV1, bottleneck=False), BatchNorm -> GroupNorm:
    conv3x3(stride) - GN - ReLU - conv3x3 - GN, + shortcut (1x1 conv(stride) - GN if projection), ReLU."""
    def __init__(self, c_in, c_out, stride, projection):
        super().__init__()
        self.conv0 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.gn0 = _gn(c_out)
        self.conv1 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.gn1 = _gn(c_out)
        self.proj = (nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), _gn(c_out))
                     if projection else None)

    def forward(self, x):
        sc = x if self.proj is None else self.proj(x)
        out = F.relu(self.gn0(self.conv0(x)))
        out = self.gn1(self.conv1(out))
        return F.relu(out + sc)

class ResNet18GN(nn.Module):
    """ResNet-18 of the LLC paper's code (expt_llc_curve.py: Haiku ResNet v1, blocks (2,2,2,2),
    channels (k,2k,4k,8k), strides (1,2,2,2), projection in groups 2-4, 7x7/2 stem + 3x3/2
    max-pool, global average pool, linear head), with GroupNorm instead of BatchNorm.
    k = --resnet-width (default 8, as in the LLC code: ~0.18M params)."""
    def __init__(self, in_ch, n_classes=10, k=8, stem="imagenet"):
        super().__init__()
        if stem == "imagenet":   # as in the LLC code: 32x32 -> 8x8 before the first block
            self.stem = nn.Sequential(nn.Conv2d(in_ch, k, 7, 2, 3, bias=False), _gn(k), nn.ReLU(),
                                      nn.MaxPool2d(3, 2, 1))
        else:                    # CIFAR-style stem (He et al. 2016, CIFAR ResNets): keeps 32x32
            self.stem = nn.Sequential(nn.Conv2d(in_ch, k, 3, 1, 1, bias=False), _gn(k), nn.ReLU())
        blocks, c = [], k
        for g, (mult, stride) in enumerate(zip((1, 2, 4, 8), (1, 2, 2, 2))):
            for b in range(2):
                blocks.append(BasicBlockGN(c, k * mult, stride if b == 0 else 1,
                                           projection=(b == 0 and g > 0)))
                c = k * mult
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(c, n_classes)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.fc(x.mean(dim=(2, 3)))

def make_model(X):
    kind = HP["model"] or ("simplecnn" if X.shape[-1] >= 28 else "cnn")
    if kind == "simplecnn":
        return SimpleCNN(X.shape[1], img=X.shape[-1])
    if kind == "vgg":
        return VGGGN(X.shape[1])
    if kind == "resnet18":
        return ResNet18GN(X.shape[1], k=HP.get("resnet_width", 8),
                          stem=HP.get("resnet_stem", "imagenet"))
    return CNN(X.shape[1])

def get_vec(m):
    return nn.utils.parameters_to_vector(m.parameters()).detach().clone()

def set_vec(m, v):
    nn.utils.vector_to_parameters(v, m.parameters())
    
#-----Local training for federated learning
def batches(n,bs,gen):
    perm = torch.randperm(n, generator=gen)
    for i in range(0,n,bs):
        yield perm[i:i+bs]
        
def local_train(model, X,Y, algo, w_global, gen, dev, state, lr, epochs=None):
    """Local training of one client (or one epoch of the central baseline).

    Optimizer (--optimizer): plain SGD, SGD with momentum (--local-momentum, PyTorch style
    buf = mu*buf + g; w -= lr*buf), or Adam (L2 weight decay added to the gradient, as in
    torch.optim.Adam). The optimizer state is local: a client starts every round with a fresh
    state (standard for FedAvg/SCAFFOLD with local momentum/Adam). The central baseline keeps
    its state across epochs (state["central_opt"]), as ordinary centralized training does.
    The gradient fed to the optimizer is: clip -> + weight decay -> SCAFFOLD correction.
    state["g_avg"] = mean over local steps of the uncorrected gradient (clip + weight decay),
    used for the SCAFFOLD control variate when the optimizer is not plain SGD.
    """
    params = list(model.parameters())
    model.train()
    steps = 0
    opt_name, mu = HP["optimizer"], HP["local_momentum"]
    if algo == "central":
        opt = state.setdefault("central_opt", {})
    else:
        opt = {}
    g_sum = None
    for _ in range(HP["local_epochs"] if epochs is None else epochs):
        for b in batches(len(Y), HP["batch_size"], gen):
            xb,yb = X[b].to(dev), Y[b].to(dev)
            if algo == "fedsam":
                # SAM: gradient at the perturbed point w + e, update applied at w
                loss = F.cross_entropy(model(xb), yb)
                grads = torch.autograd.grad(loss, params)
                grad_norm = torch.sqrt(sum(g.pow(2).sum() for g in grads))
                scale = HP["sam_rho"] / (grad_norm + 1e-12)
                with torch.no_grad():
                    e_w = [g * scale for g in grads]
                    for p, e in zip(params, e_w):
                        p.add_(e)
                loss = F.cross_entropy(model(xb), yb)
                grads = torch.autograd.grad(loss, params)
                with torch.no_grad():
                    for p, e in zip(params, e_w):
                        p.sub_(e)
            else:
                loss = F.cross_entropy(model(xb), yb)
                if algo == "fedprox":
                    w_vec = nn.utils.parameters_to_vector(params)
                    loss = loss + 0.5 * HP["prox_mu"] * (w_vec - w_global).pow(2).sum()
                grads = torch.autograd.grad(loss, params)
            g = torch.cat([gr.reshape(-1) for gr in grads])
            with torch.no_grad():
                if HP["clip"] > 0:              # clip_grad_norm_(max_norm=clip)
                    gn = g.norm()
                    if gn > HP["clip"]:
                        g = g * (HP["clip"] / gn)
                w = get_vec(model)
                if HP["weight_decay"] > 0:
                    g = g + HP["weight_decay"] * w
                g_sum = g.clone() if g_sum is None else g_sum + g
                if algo == "scaffold":
                    # SCAFFOLD correction: g - c_i + c
                    g = g - state["c_i"] + state["c"]
                if opt_name == "adam":
                    b1, b2 = HP["adam_betas"]
                    if "m" not in opt:
                        opt.update(m=torch.zeros_like(g), v=torch.zeros_like(g), t=0)
                    opt["t"] += 1
                    opt["m"].mul_(b1).add_(g, alpha=1 - b1)
                    opt["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                    m_hat = opt["m"] / (1 - b1 ** opt["t"])
                    v_hat = opt["v"] / (1 - b2 ** opt["t"])
                    step = m_hat / (v_hat.sqrt() + HP["adam_eps"])
                elif mu > 0:
                    opt["buf"] = g.clone() if "buf" not in opt else opt["buf"].mul_(mu).add_(g)
                    step = opt["buf"]
                else:
                    step = g
                set_vec(model, w - lr * step)
            steps += 1
    state["g_avg"] = g_sum / max(steps, 1) if g_sum is not None else None
    return get_vec(model), steps

def fedcg_round(model, clients, w_g, gen, dev, state):
    raise NotImplementedError("fedcg is not implemented yet")

@torch.no_grad()
def evaluate(model, X,Y, dev, bs=512):
    model.eval()
    correct, loss, ent, n = 0, 0.0, 0.0, len(Y)
    for i in range(0, n, bs):
        out = model(X[i:i+bs].to(dev))
        yb = Y[i:i+bs].to(dev)
        p = F.softmax(out, 1)
        correct += (p.argmax(1) == yb).float().sum().item()
        loss += F.cross_entropy(out, yb, reduction="sum").item()
        ent += -(p*p.clamp_min(1e-12).log()).sum().item()
    return dict(loss=loss/n, acc=correct/n, ent=ent/n)

#------------------------ client split (shared with llc.py, so both see the same clients)
def make_clients(data, part, seed):
    """Training clients, held-out clients and their index lists, exactly as in training."""
    Xtr, Ytr = data[0], data[1]
    probe = probe_indices(len(Ytr))
    pool = np.setdiff1d(np.arange(len(Ytr)), probe)
    n_tr = HP["n_clients"]
    split = partition(Ytr[pool], n_tr + HP["n_heldout"], part, seed)
    split = [pool[s].tolist() for s in split]
    train_idx, held_idx = split[:n_tr], split[n_tr:]
    return train_idx, held_idx, probe

#------------------------ Phase 1: training (the LLC is measured afterwards by llc.py)
def run_one(algo, part, seed, data, data_name, out_dir, dev, overwrite=False):
    name = f"{algo}_{part}_{seed}"
    if not overwrite and os.path.exists(os.path.join(out_dir, name + ".json")):
        print(f"Skipping {name} (already exists)")
        return
    Xtr, Ytr, Xte, Yte = data
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    train_idx, held_idx, probe = make_clients(data, part, seed)
    n_tr = HP["n_clients"]
    clients = [(Xtr[i], Ytr[i]) for i in train_idx]
    sizes = torch.tensor([len(i) for i in train_idx], dtype=torch.float32)
    m_active = max(1, int(round(HP["active_ratio"] * n_tr)))
    sel_rng = np.random.default_rng(seed + 31337)   # which clients train in each round
    pooled_idx = sum(train_idx, [])
    held_all = sum(held_idx, [])
    Xpool, Ypool = Xtr[pooled_idx], Ytr[pooled_idx]   # union of the training clients' data
    Xheld, Yheld = Xtr[held_all], Ytr[held_all]       # clients that never take part in training

    model = make_model(Xtr).to(dev)
    w_g = get_vec(model)
    w_init = w_g.clone()
    d = w_g.numel()
    state = {}
    if algo == "scaffold":
        state["c"] = torch.zeros(d, device=dev)
        state["c_all"] = [torch.zeros(d, device=dev) for _ in clients]

    curve, checkpoints = [], []
    best = dict(score=-float("inf"))
    best_loss = dict(loss=float("inf"))   # used only with --target-loss
    target_hit = None
    server_m = torch.zeros_like(w_g)
    t0 = time.time()
    for r in range(HP["rounds"]):
        if algo == "fedcg":
            w_g = fedcg_round(model, clients, w_g, gen, dev, state)
            continue
        # partial participation: m_active clients drawn at random, local lr decayed per round
        lr_r = HP["lr"] * HP["lr_decay"] ** r
        if algo == "central":
            # centralized baseline: one "round" = one SGD epoch over the pooled data of all
            # training clients (same model, batch size, lr schedule, weight decay, clipping).
            # Same sample budget as one FL round (10% of clients x 10 local epochs ~ 1 epoch).
            set_vec(model, w_g.clone())
            w_g, _ = local_train(model, Xpool, Ypool, algo, w_g, gen, dev, state, lr_r, epochs=1)
            selected = np.arange(n_tr)
        else:
            selected = np.sort(sel_rng.choice(n_tr, size=m_active, replace=False))
        new_ws, new_cs = [], []
        for k in ([] if algo == "central" else selected):
            X, Y = clients[k]
            set_vec(model, w_g.clone())
            if algo == "scaffold":
                state["c_i"] = state["c_all"][k]
            w_k, steps = local_train(model, X, Y, algo, w_g, gen, dev, state, lr_r)
            new_ws.append(w_k)
            if algo == "scaffold":
                if HP["optimizer"] == "sgd" and HP["local_momentum"] == 0:
                    # option II of the SCAFFOLD paper
                    c_new = state["c_i"] - state["c"] + (w_g - w_k) / (steps * lr_r)
                else:
                    # with momentum / Adam, (w_g - w_k)/(K lr) no longer estimates the gradient;
                    # use the mean local gradient, which is what option II equals for plain SGD
                    c_new = state["g_avg"]
                new_cs.append(c_new)
        # average of the active clients, weighted by their data size; server step
        #   delta = w_g - avg;  m = beta*m + delta;  w_g = w_g - server_lr * m
        # server_lr=1, beta=0 is plain FedAvg; beta>0 is FedAvgM (Hsu et al. 2019), which damps
        # the round-to-round jumps from partial participation on non-IID clients
        if algo != "central":
            a = sizes[selected] / sizes[selected].sum()
            w_avg = sum(float(ak) * w for ak, w in zip(a, new_ws))
            server_m = HP["server_momentum"] * server_m + (w_g - w_avg)
            w_g = w_g - HP["server_lr"] * server_m
        if algo == "scaffold":         # only active clients refresh c_i; c += sum(dc_i) / N
            delta = sum(c_new - state["c_all"][k] for c_new, k in zip(new_cs, selected))
            state["c"] = state["c"] + delta / n_tr
            for c_new, k in zip(new_cs, selected):
                state["c_all"][k] = c_new

        # checkpoint w_g (+ the clients aggregated into it) for llc.py; no LLC here
        last = r == HP["rounds"] - 1
        save = HP["save_every"] > 0 and (r + 1) % HP["save_every"] == 0 and not last
        if save:
            ck_dir = os.path.join(out_dir, name + "_ckpt")
            os.makedirs(ck_dir, exist_ok=True)
            set_vec(model, w_g.clone())
            torch.save(dict(w=model.state_dict(), clients=selected.tolist(), round=r + 1),
                       os.path.join(ck_dir, f"r{r+1:05d}.pt"))
            checkpoints.append(dict(round=r + 1, file=os.path.join(name + "_ckpt", f"r{r+1:05d}.pt"),
                                    clients=selected.tolist()))

        # accuracy of the global model over training (always at checkpoint rounds)
        if (r + 1) % HP["eval_every"] == 0 or last or save:
            set_vec(model, w_g.clone())
            tr = evaluate(model, Xpool, Ypool, dev)
            te = evaluate(model, Xte, Yte, dev)
            ho = evaluate(model, Xheld, Yheld, dev)
            curve.append(dict(round=r + 1, train_loss=tr["loss"], train_acc=tr["acc"],
                              test_loss=te["loss"], test_acc=te["acc"],
                              heldout_loss=ho["loss"], heldout_acc=ho["acc"]))
            # best global model so far, on all training clients' data: highest training accuracy
            # (or lowest training loss, --best-by train_loss). Never chosen on test / held-out
            # data: those are the generalization targets.
            score = tr["acc"] if HP["best_by"] == "train_acc" else -tr["loss"]
            is_best = score > best["score"]
            if is_best:
                best = dict(score=score, w=w_g.clone(), round=r + 1, clients=selected.tolist())
            if HP.get("target_loss") is not None and tr["loss"] < best_loss["loss"]:
                best_loss = dict(loss=tr["loss"], w=w_g.clone(), round=r + 1, clients=selected.tolist())
            print(f"  round {r+1:>4}: train loss {tr['loss']:.4f}  train acc {tr['acc']:.3f}  "
                  f"test acc {te['acc']:.3f}  held-out acc {ho['acc']:.3f}"
                  f"{'  *best' if is_best else ''}")
            # --target-loss: freeze w* at the first evaluated round whose training loss is at or
            # below the target, and stop. Gives central and FL models at a matched training loss.
            if HP.get("target_loss") is not None and tr["loss"] <= HP["target_loss"]:
                target_hit = dict(w=w_g.clone(), round=r + 1, clients=selected.tolist())
                print(f"  reached target training loss {HP['target_loss']} at round {r+1}: stop")
                break

    # w* = target-loss model, best (highest train acc / lowest train loss) or final global model;
    # frozen and saved for llc.py
    if HP.get("target_loss") is not None:
        if target_hit is None:
            print(f"  WARNING: target training loss {HP['target_loss']} never reached; "
                  f"w* = lowest-training-loss model instead")
            w_star, star_round, star_clients = best_loss["w"], best_loss["round"], best_loss["clients"]
        else:
            w_star, star_round, star_clients = target_hit["w"], target_hit["round"], target_hit["clients"]
    elif HP["w_star"] == "best":
        w_star, star_round, star_clients = best["w"], best["round"], best["clients"]
    else:
        w_star, star_round, star_clients = w_g, HP["rounds"], selected.tolist()
    set_vec(model, w_star)
    model.eval()
    if HP.get("target_loss") is not None:
        print(f"  w* = global model at target training loss {HP['target_loss']}, round {star_round}")
    else:
        by = f" (by {HP['best_by']})" if HP["w_star"] == "best" else ""
        print(f"  w* = {HP['w_star']} global model{by}, round {star_round}")
    res = dict(
        algo=algo, partition=part, seed=seed, data=data_name, hp=HP,
        minutes=(time.time() - t0) / 60,
        train=evaluate(model, Xpool, Ypool, dev),
        test=evaluate(model, Xte, Yte, dev),
        heldout=evaluate(model, Xheld, Yheld, dev),
        heldout_per_client=[evaluate(model, Xtr[i], Ytr[i], dev)["acc"] for i in held_idx],
        train_per_client=[evaluate(model, X, Y, dev)["acc"] for X, Y in clients],
        probe=evaluate(model, Xtr[probe], Ytr[probe], dev),
        client_sizes=[len(i) for i in train_idx],
        heldout_sizes=[len(i) for i in held_idx],
        w_star_round=star_round,            # the round w* comes from
        final_clients=star_clients,         # the clients aggregated into w* in that round
    )
    res["gen_gap"] = res["train"]["acc"] - res["test"]["acc"]
    res["curve"] = curve
    res["checkpoints"] = checkpoints     # intermediate w_g; the final one is <run>.pt
    w_init_model = make_model(Xtr)
    set_vec(w_init_model, w_init.cpu())
    torch.save(dict(w_star=model.state_dict(), w_init=w_init_model.state_dict(),
                    final_clients=star_clients, w_star_round=star_round),
               os.path.join(out_dir, name + ".pt"))
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"{name}: train {res['train']['acc']:.3f}  test {res['test']['acc']:.3f}  "
          f"held-out {res['heldout']['acc']:.3f}  ({res['minutes']:.1f} min)  w* saved")


#------------------------ training plots
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e6cd8"]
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

def _part_key(p):
    return -1.0 if p == "iid" else -float(p)       # iid, 0.5, 0.1: increasing heterogeneity

def plot_training(folder):
    """<run>_train.pdf per run, and training_curves.pdf comparing all runs of the folder:
    one column per partition, rows = training loss / test accuracy / held-out accuracy,
    one colour per algorithm (thin: seeds, thick: mean over seeds)."""
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(f) as fh:
            r = json.load(fh)
        if r.get("curve") and "train_loss" in r["curve"][0]:
            r["_name"] = os.path.basename(f)[:-5]
            runs.append(r)
    if not runs:
        return
    line = dict(lw=2)

    # per run
    for r in runs:
        c = r["curve"]
        x = [e["round"] for e in c]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3))
        a1.plot(x, [e["train_loss"] for e in c], color=SERIES[0], label="Train", **line)
        a1.plot(x, [e["test_loss"] for e in c], color=SERIES[1], label="Test", **line)
        a1.set_ylabel("Cross-entropy loss")
        for i, (k, lab) in enumerate([("train_acc", "Train"), ("test_acc", "Test"),
                                      ("heldout_acc", "Held-out clients")]):
            a2.plot(x, [e[k] for e in c], color=SERIES[i], label=lab, **line)
        a2.set_ylabel("Accuracy")
        a2.set_ylim(0, 1)
        for ax in (a1, a2):
            if "w_star_round" in r:
                ax.axvline(r["w_star_round"], color=INK2, lw=1, ls=":")
            ax.set_xlabel("Communication round (dotted: w*)")
            ax.legend(fontsize=7, frameon=False, labelcolor=INK2, ncol=3, loc="lower left",
                      bbox_to_anchor=(0, 1.0))
            _style(ax)
        fig.suptitle(f"{r['algo']}, partition={r['partition']}, seed={r['seed']}",
                     fontsize=9, color=INK, y=1.06)
        fig.savefig(os.path.join(folder, r["_name"] + "_train.pdf"), bbox_inches="tight")
        plt.close(fig)

    # all runs
    parts = sorted({r["partition"] for r in runs}, key=_part_key)
    algos = sorted({r["algo"] for r in runs})
    rows = [("train_loss", "Training loss"), ("test_acc", "Test accuracy"),
            ("heldout_acc", "Held-out client acc.")]
    fig, axes = plt.subplots(len(rows), len(parts), figsize=(3.6 * len(parts), 2.4 * len(rows)),
                             sharex=True, sharey="row", squeeze=False)
    for j, p in enumerate(parts):
        for i, (k, lab) in enumerate(rows):
            ax = axes[i, j]
            for ai, a in enumerate(algos):
                sub = [r for r in runs if r["partition"] == p and r["algo"] == a]
                if not sub:
                    continue
                col = SERIES[ai % len(SERIES)]
                for r in sub:
                    ax.plot([e["round"] for e in r["curve"]], [e[k] for e in r["curve"]],
                            color=col, lw=0.8, alpha=0.35)
                n = min(len(r["curve"]) for r in sub)
                x = [e["round"] for e in sub[0]["curve"][:n]]
                y = np.mean([[e[k] for e in r["curve"][:n]] for r in sub], 0)
                ax.plot(x, y, color=col, label=f"{a} ({len(sub)} seeds)", **line)
            if i == 0:
                ax.set_title(f"partition = {p}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(lab)
            if i == len(rows) - 1:
                ax.set_xlabel("Communication round")
            _style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    for ax in axes[0]:
        hh, ll = ax.get_legend_handles_labels()
        if len(ll) > len(l):
            h, l = hh, ll
    fig.legend(h, l, fontsize=8, frameon=False, labelcolor=INK2, ncol=len(l),
               loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "training_curves.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training_curves.pdf and {len(runs)} <run>_train.pdf in {folder}")


def main():
    ap = argparse.ArgumentParser(description="Phase 1: train the federated models and save w*. "
                                             "Then run llc.py on the output folder.")
    ap.add_argument("--data", default="cifar10")
    ap.add_argument("--out", default="zoo")
    ap.add_argument("--algos", nargs="+", type=str.lower, choices=ALGORITHMS,
                    default=[a for a in ALGORITHMS if a not in ("fedcg", "central")])
    ap.add_argument("--partitions", nargs="+", default=PARTITIONS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--rounds", type=int, default=HP["rounds"])
    ap.add_argument("--eval-every", type=int, default=HP["eval_every"],
                    help="record accuracies every k rounds")
    ap.add_argument("--w-star", choices=["best", "final"], default=HP["w_star"],
                    help="best: best global model on the training data (see --best-by, checked "
                         "every --eval-every rounds); final: the last round's global model")
    ap.add_argument("--best-by", choices=["train_acc", "train_loss"], default=HP["best_by"],
                    help="criterion for the best global model (training data only)")
    ap.add_argument("--target-loss", type=float, default=None,
                    help="stop at the first evaluated round whose training loss is <= this value "
                         "and use that model as w* (overrides --w-star). Use the same value for "
                         "central and FL runs to compare them at a matched training loss; "
                         "--rounds is then the maximum")
    ap.add_argument("--save-every", type=int, default=HP["save_every"],
                    help="save the global model every k rounds for llc.py (0 = final only)")
    ap.add_argument("--n-clients", type=int, default=HP["n_clients"], help="training clients")
    ap.add_argument("--n-heldout", type=int, default=HP["n_heldout"],
                    help="clients that never train (unseen-client test)")
    ap.add_argument("--active-ratio", type=float, default=HP["active_ratio"],
                    help="fraction of training clients sampled each round")
    ap.add_argument("--local-epochs", type=int, default=HP["local_epochs"])
    ap.add_argument("--batch-size", type=int, default=HP["batch_size"])
    ap.add_argument("--lr", type=float, default=HP["lr"], help="local learning rate")
    ap.add_argument("--lr-decay", type=float, default=HP["lr_decay"], help="per-round lr decay")
    ap.add_argument("--weight-decay", type=float, default=HP["weight_decay"])
    ap.add_argument("--optimizer", choices=["sgd", "adam"], default=HP["optimizer"],
                    help="local optimizer (clients, and the central baseline). Adam usually "
                         "needs a much smaller --lr, e.g. 1e-3")
    ap.add_argument("--local-momentum", type=float, default=HP["local_momentum"],
                    help="SGD momentum inside local training (0 = plain SGD); reset every round "
                         "for FL clients, kept across epochs for central")
    ap.add_argument("--clip", type=float, default=HP["clip"], help="gradient-norm clip, 0 = off")
    ap.add_argument("--prox-mu", type=float, default=HP["prox_mu"])
    ap.add_argument("--sam-rho", type=float, default=HP["sam_rho"])
    ap.add_argument("--model", choices=["simplecnn", "vgg", "resnet18", "cnn"], default=HP["model"],
                    help="simplecnn: LeNet-5 62K; vgg: 6-conv GroupNorm 0.29M; resnet18: ResNet-18 "
                         "of the LLC paper's code with GroupNorm, width --resnet-width; "
                         "default: simplecnn for CIFAR-10, cnn for digits")
    ap.add_argument("--resnet-width", type=int, default=HP["resnet_width"],
                    help="ResNet-18 base width k (channels k,2k,4k,8k); 8 as in the LLC code")
    ap.add_argument("--resnet-stem", choices=["imagenet", "cifar"], default=HP["resnet_stem"],
                    help="imagenet: 7x7/2 conv + max-pool, as in the LLC code (32x32 -> 8x8); "
                         "cifar: 3x3/1 conv, no pool (keeps 32x32; ~16x more compute, higher accuracy)")
    ap.add_argument("--server-lr", type=float, default=HP["server_lr"])
    ap.add_argument("--server-momentum", type=float, default=HP["server_momentum"],
                    help="0 = FedAvg aggregation, 0.9 = FedAvgM")
    ap.add_argument("--no-plots", action="store_true", help="do not save the training plots")
    ap.add_argument("--plot-only", action="store_true",
                    help="only redraw the training plots of the runs in --out (no training)")
    ap.add_argument("--overwrite", action="store_true", help="retrain runs that already exist")
    args = ap.parse_args()
    HP.update(rounds=args.rounds, eval_every=args.eval_every, save_every=args.save_every, w_star=args.w_star, best_by=args.best_by,
              n_clients=args.n_clients,
              n_heldout=args.n_heldout, active_ratio=args.active_ratio,
              local_epochs=args.local_epochs, batch_size=args.batch_size, lr=args.lr,
              lr_decay=args.lr_decay, weight_decay=args.weight_decay, clip=args.clip,
              prox_mu=args.prox_mu, sam_rho=args.sam_rho, model=args.model,
              server_lr=args.server_lr, server_momentum=args.server_momentum,
              target_loss=args.target_loss, optimizer=args.optimizer,
              local_momentum=args.local_momentum, resnet_width=args.resnet_width,
              resnet_stem=args.resnet_stem)
    if args.optimizer == "adam" and args.local_momentum > 0:
        ap.error("--local-momentum only applies to --optimizer sgd (Adam has its own betas)")

    if args.plot_only:
        plot_training(args.out)
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    data = data_load(args.data)
    for algo, part, seed in itertools.product(args.algos, args.partitions, args.seeds):
        try:
            run_one(algo, part, seed, data, args.data, args.out, dev, overwrite=args.overwrite)
        except NotImplementedError as e:
            print(f"skip {algo}_{part}_s{seed}: {e}")
    if not args.no_plots:
        plot_training(args.out)
    print(f"\nTraining done. Next: py llc.py {args.out}")

if __name__ == "__main__":
    main()
