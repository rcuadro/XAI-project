"""
MLP hyperparameter search to control overfitting.

  python tune_mlp.py noreg   -> MLPs WITHOUT regularisation (shows the overfitting)
  python tune_mlp.py         -> grid: size x dropout x weight decay (3 seeds,
                                with early stopping) -> results/mlp_tuning.csv

Uses the same train/val/test split as nn_explain.py.
"""
import itertools, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

from pathlib import Path
ROOT = Path(__file__).parent
df = pd.read_csv(ROOT / "data" / "speed_dating_clean.csv")
T = ["w_dec", "m_dec"]; F = [c for c in df.columns if c not in T]
X, Y = df[F].values.astype(np.float32), df[T].values.astype(np.float32)
strat = Y[:, 0] * 2 + Y[:, 1]
Xtr, Xte, Ytr, Yte, s_tr, _ = train_test_split(X, Y, strat, test_size=0.2, random_state=0, stratify=strat)
Xtr, Xva, Ytr, Yva = train_test_split(Xtr, Ytr, test_size=0.2, random_state=0, stratify=s_tr)
sc = StandardScaler().fit(Xtr); Xtr, Xva, Xte = [sc.transform(a).astype(np.float32) for a in (Xtr, Xva, Xte)]
print("sizes", len(Xtr), len(Xva), len(Xte))

def metrics(P, Y):
    return [roc_auc_score(Y[:, k], P[:, k]) for k in range(2)] + [np.mean([log_loss(Y[:, k], P[:, k]) for k in range(2)])]

# baseline logistic
P = {}
for name, A in [("tr", Xtr), ("va", Xva)]:
    P[name] = np.column_stack([LogisticRegression(max_iter=1000).fit(Xtr, Ytr[:, k]).predict_proba(A)[:, 1] for k in range(2)])
print("LOGREG tr", np.round(metrics(P["tr"], Ytr), 3), "va", np.round(metrics(P["va"], Yva), 3))

def mlp(h, p):
    layers, d = [], len(F)
    for w in h:
        layers += [nn.Linear(d, w), nn.ReLU(), nn.Dropout(p)]; d = w
    return nn.Sequential(*layers, nn.Linear(d, 2))

def train(h, p, wd, lr=1e-3, seed=0, max_ep=500, patience=30, early=True):
    torch.manual_seed(seed)
    m = mlp(h, p); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd); lossf = nn.BCEWithLogitsLoss()
    xt, yt, xv, yv = map(torch.tensor, (Xtr, Ytr, Xva, Yva))
    best, best_state, bad, best_ep = 1e9, None, 0, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(max_ep):
        m.train()
        for idx in torch.randperm(len(xt), generator=g).split(64):
            opt.zero_grad(); lossf(m(xt[idx]), yt[idx]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = lossf(m(xv), yv).item()
        if vl < best - 1e-4: best, bad, best_ep = vl, 0, ep; best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if early and bad >= patience: break
    if early: m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        ptr, pva = torch.sigmoid(m(xt)).numpy(), torch.sigmoid(m(xv)).numpy()
    return metrics(ptr, Ytr), metrics(pva, Yva), best_ep

mode = sys.argv[1] if len(sys.argv) > 1 else "grid"
if mode == "noreg":
    for h in [(32,), (64, 32), (128, 64)]:
        tr, va, ep = train(h, 0.0, 0.0, max_ep=300, early=False)
        print("NO-REG", h, "tr", np.round(tr, 3), "va", np.round(va, 3))
else:
    rows = []
    for h, p, wd in itertools.product([(16,), (32, 16), (64, 32)], [0.0, 0.2, 0.4], [0.0, 1e-3, 1e-2]):
        res = [train(h, p, wd, seed=s) for s in range(3)]
        tr = np.mean([r[0] for r in res], 0); va = np.mean([r[1] for r in res], 0); ep = np.mean([r[2] for r in res])
        rows.append(dict(h=str(h), p=p, wd=wd, tr_auc_w=tr[0], tr_auc_m=tr[1], va_auc_w=va[0], va_auc_m=va[1],
                         tr_loss=tr[2], va_loss=va[2], gap=va[2] - tr[2], ep=ep))
        print(rows[-1], flush=True)
    r = pd.DataFrame(rows).sort_values("va_loss")
    pd.set_option("display.width", 200); print(r.round(3).to_string(index=False))
    (ROOT / "results").mkdir(exist_ok=True); r.round(4).to_csv(ROOT / "results" / "mlp_tuning.csv", index=False)
