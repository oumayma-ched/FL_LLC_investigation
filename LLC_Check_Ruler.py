import sys, math, itertools
import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau
from sklearn.datasets import load_digits

torch.set_num_threads(2)

def estimate_llc(model, loss_fn,X,Y, eps,gamma, n_chains=4, steps=400,burnin=100, batch =None, seed=42):
    n= X.shape[0]
    nbeta = n/ math.log(n)
    #w_star = model.get_weights()
    w_star =[ p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        L0= loss_fn(model(X),Y).item()
    
    chains, healthy= [], True
    for c in range(n_chains):
        g = torch.Generator().manual_seed(seed*1000+c)
        with torch.no_grad():
            for p,p0 in zip(model.parameters(), w_star):
                p.copy_(p0)
        losses = []
        for t in range(steps):
            if batch is None:
                Xb, Yb = X,Y
            else:
                idx = torch.randint(0, n, (batch,), generator=g)
                Xb, Yb = X[idx], Y[idx]
            model.zero_grad()
            loss = loss_fn(model(Xb),Yb)
            loss.backward()
            with torch.no_grad():
                for p,p0 in zip(model.parameters(), w_star):
                    drift = nbeta*p.grad+gamma * (p-p0)
                    noise = torch.randn(p.shape, generator=g)* math.sqrt(eps)
                    p.add_(-0.5*drift*eps + noise)
            if t>=burnin:
                losses.append(loss.item())
        losses = np.array(losses)
        if not np.all(np.isfinite(losses)):
            healthy = False
            chains.append(float('nan'))
            continue
        h= len(losses) //2
        if losses[h:].mean() > losses[:h].mean()+3*losses[:h].std()+ 1e-12:
            healthy = False
        chains.append(nbeta*(losses.mean() - L0))
    with torch.no_grad():
        for p,p0 in zip(model.parameters(), w_star):
            p.copy_(p0)
    chains = np.array(chains)
    if np.nanmean(chains) < 0:
        healthy = False
    return float(np.nanmean(chains)), chains, healthy

#-------------------- linear regression --------------------
def test_linreg():
    n = 5000
    print (f"{'d':>3}{'True':>6}" + "".join(f"{eps:>9.0e}" for eps in EPS_LIN))
    for d in [1,2,5,10,20]:
        torch.manual_seed(d)
        X = torch.randn(n,d)
        w_true = torch.randn(d,1)
        Y = X@w_true + 0.1*torch.randn(n,1)
        
        model = nn.Linear(d,1,bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.linalg.lstsq(X, Y).solution.T)
        loss_fn = lambda out,y: 0.5 * torch.mean((out - y)**2).mean()
        
        row=[]
        for eps in EPS_LIN:
            est,_,ok = estimate_llc(model, loss_fn,X,Y, eps=eps, gamma=1.0, n_chains=4, steps=2000,burnin=500)
            row.append(f"{est:7.2f}" if ok else "!")
        print (f"{d:>3}{d/2:>6.1f}"+"".join(f"{r:>9}"for r in row))
        
EPS_LIN = [1e-5, 3e-5, 1e-4, 3e-4]

#-------------------- simple CNN --------------------
class SimpleCNN(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.c1 = nn.Conv2d(1, width,3, padding=1)
        self.n1 = nn.GroupNorm(2,width)
        self.c2 = nn.Conv2d(width, 2*width, 3, padding=1)
        self.n2 = nn.GroupNorm(2, 2*width)
        self.fc2 = nn.Linear(2*width * 4 * 4, 10)

    def forward(self, x):
        x = F.relu(self.n1(self.c1(x)))
        x = F.max_pool2d(F.relu(self.n2(self.c2(x))), 2)
        return self.fc2(x.flatten(1))
    
def load_digits_tensors():
    
    digits = load_digits()
    X = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1)/16.0
    Y = torch.tensor(digits.target, dtype=torch.long)
    return X,Y


def train(model, X,Y, epochs=300, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(X),Y)
        loss.backward()
        opt.step()
    return model

def test_cnn():
    X,Y = load_digits_tensors()
    noise_levels = [0.0, 0.1, 0.2, 0.35, 0.5]
    models,Ys = [],[]
    for i,q in enumerate(noise_levels):
        torch.manual_seed(i)
        Yq = Y.clone()
        flip = torch.rand(len(Y)) < q
        Yq[flip] = torch.randint(0,10,(int(torch.sum(flip)),))
        m= train(SimpleCNN(), X,Yq)
        with torch.no_grad():
            p = F.softmax(m(X),1)
            ent = -(p*p.clamp_min(1e-12).log()).sum(1).mean().item()
            tr = F.cross_entropy(m(X),Yq).item()
        print (f"Noise {q:>4.2f}  Train loss {tr:>6.3f}  Entropy {ent:>6.3f}")
        models.append(m); Ys.append(Yq)
    settings = list(itertools.product([1e-5, 3e-5], [100.0, 1000.0]))
    tables= np.zeros((len(noise_levels), len(settings)))
    print ("\nLLC  per model (rows) and setting (columns: eps, gamma)")
    for i, (m,Yq) in enumerate(zip(models,Ys)):
        cells = []
        for j, (eps,gamma) in enumerate(settings):
            est,_,ok = estimate_llc(m, F.cross_entropy,X,Yq, eps=eps, gamma=gamma, n_chains=2, steps=400,burnin=100, batch=126, seed=j)
            tables[i,j] = est 
            cells.append(f"{est:8.1f}" if ok else "!")
        print (f"Noise {noise_levels[i]:>.2f}  " + "".join(f"{c:>11}" for c in cells))
        
    taus = [kendalltau(tables[:,a], tables[:,b]).correlation for a, b in itertools.combinations(range(len(settings)), 2)]
    print ("Kendall tau correlations between settings: ", taus)
    print ("PASS" if min(taus) >= 0.8 else "FAIL")
            
if __name__ == "__main__":
    {"linreg": test_linreg, "cnn": test_cnn}[sys.argv[1]]()
        