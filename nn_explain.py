"""
MLP + explanations (SHAP and gradient saliency) on data/speed_dating_clean.csv

Run (conda env `pytorch_gpu`):
    python nn_explain.py

What it does:
  1. Trains a small MLP (2 hidden layers) with two outputs:
       P(she says yes) = w_dec      and      P(he says yes) = m_dec
     P(match) = P(she says yes) * P(he says yes).
     Against overfitting: dropout + weight decay + early stopping on validation.
  2. SHAP (as in Lab 2): beeswarm (summary), bar (global importance),
     scatter (dependence) and waterfall plots for a few examples.
     SHAP explains the PROBABILITY of each output.
  3. Gradient saliency (as in Lab 3): the vanilla gradient of the output logit
     w.r.t. the input, in absolute value. Inputs are standardised, so a
     saliency of s means "moving this feature by 1 std changes the logit by ~s".

Figures -> figures/nn/ , model -> models/mlp.pt , tables -> results/
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Configuration (chosen with the grid search in tune_mlp.py)
# ----------------------------------------------------------------------------
SEED = 0
HIDDEN = (32, 16)  # 2 hidden layers
DROPOUT = 0.2
WEIGHT_DECAY = 1e-2  # L2 penalty in Adam: what reduces overfitting the most here
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 500
PATIENCE = 30  # early stopping on the validation loss
N_BACKGROUND = 100  # training samples used as SHAP background

ROOT = Path(__file__).parent
FIG = ROOT / "figures" / "nn"
RES = ROOT / "results"
for d in (FIG, RES, ROOT / "models"):
    d.mkdir(parents=True, exist_ok=True)

TARGETS = ["w_dec", "m_dec"]
TARGET_NAMES = {"w_dec": "P(she says yes)", "m_dec": "P(he says yes)"}

torch.manual_seed(SEED)
np.random.seed(SEED)

# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
df = pd.read_csv(ROOT / "data" / "speed_dating_clean.csv")
FEATURES = [c for c in df.columns if c not in TARGETS]
X_raw = df[FEATURES].values.astype(np.float32)
Y = df[TARGETS].values.astype(np.float32)

# split stratified on the (she, he) combination -> 64% train, 16% val, 20% test
strat = Y[:, 0] * 2 + Y[:, 1]
idx_trval, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=strat)
idx_tr, idx_va = train_test_split(idx_trval, test_size=0.2, random_state=SEED, stratify=strat[idx_trval])

scaler = StandardScaler().fit(X_raw[idx_tr])
X = scaler.transform(X_raw).astype(np.float32)
Xtr, Xva, Xte = X[idx_tr], X[idx_va], X[idx_te]
Ytr, Yva, Yte = Y[idx_tr], Y[idx_va], Y[idx_te]
Xte_raw = X_raw[idx_te]  # original values, used for display in the plots
print(f"train {len(Xtr)} | val {len(Xva)} | test {len(Xte)} | {len(FEATURES)} features")


# ----------------------------------------------------------------------------
# 2. Model and training
# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, n_in, hidden, p):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(p)]
            d = h
        layers.append(nn.Linear(d, 2))  # 2 logits: [she, he]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


model = MLP(len(FEATURES), HIDDEN, DROPOUT)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = nn.BCEWithLogitsLoss()
xt, yt, xv, yv = map(torch.from_numpy, (Xtr, Ytr, Xva, Yva))

history, best_loss, best_state, bad = [], np.inf, None, 0
for epoch in range(MAX_EPOCHS):
    model.train()
    for b in torch.randperm(len(xt)).split(BATCH):
        opt.zero_grad()
        loss_fn(model(xt[b]), yt[b]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        tr_loss, va_loss = loss_fn(model(xt), yt).item(), loss_fn(model(xv), yv).item()
    history.append((tr_loss, va_loss))
    if va_loss < best_loss - 1e-4:
        best_loss, bad, best_epoch = va_loss, 0, epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE:
            break
model.load_state_dict(best_state)
model.eval()
torch.save({"state_dict": model.state_dict(), "features": FEATURES, "hidden": HIDDEN,
            "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_}, ROOT / "models" / "mlp.pt")
print(f"early stopping: best epoch {best_epoch} (stopped at {epoch})")

# learning curve
h = np.array(history)
plt.figure(figsize=(6, 4))
plt.plot(h[:, 0], label="train")
plt.plot(h[:, 1], label="validation")
plt.axvline(best_epoch, ls="--", c="gray", label="selected model")
plt.xlabel("epoch"); plt.ylabel("BCE (mean of the 2 outputs)"); plt.legend(); plt.title("Learning curve")
plt.tight_layout(); plt.savefig(FIG / "learning_curve.png", dpi=150); plt.close()


def predict_proba(x_np):
    """standardised x (n, d) -> probabilities (n, 2)."""
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(x_np, dtype=torch.float32))).numpy()


# ----------------------------------------------------------------------------
# 3. Evaluation (+ logistic regression as a reference)
# ----------------------------------------------------------------------------
logreg = [LogisticRegression(max_iter=1000).fit(Xtr, Ytr[:, k]) for k in range(2)]


def report(name, P, Y):
    row = {"model/split": name}
    for k, t in enumerate(TARGETS):
        row[f"AUC {t}"] = roc_auc_score(Y[:, k], P[:, k])
        row[f"acc {t}"] = accuracy_score(Y[:, k], P[:, k] > 0.5)
        row[f"logloss {t}"] = log_loss(Y[:, k], P[:, k])
    match, p_match = Y[:, 0] * Y[:, 1], P[:, 0] * P[:, 1]
    row["AUC match"] = roc_auc_score(match, p_match)
    return row


rows = []
for split, Xs, Ys in [("train", Xtr, Ytr), ("val", Xva, Yva), ("test", Xte, Yte)]:
    rows.append(report(f"MLP {split}", predict_proba(Xs), Ys))
    P_lr = np.column_stack([m.predict_proba(Xs)[:, 1] for m in logreg])
    rows.append(report(f"LogReg {split}", P_lr, Ys))
metrics = pd.DataFrame(rows).set_index("model/split")
metrics = metrics.loc[[f"{m} {s}" for m in ("MLP", "LogReg") for s in ("train", "val", "test")]]
metrics.round(3).to_csv(RES / "nn_metrics.csv")
print("\nMetrics:\n", metrics.round(3).to_string())

P_te = predict_proba(Xte)

# ----------------------------------------------------------------------------
# 4. SHAP
# ----------------------------------------------------------------------------
print("\nComputing SHAP values...")
background = shap.sample(Xtr, N_BACKGROUND, random_state=SEED)
shap_expl = {}
for k, t in enumerate(TARGETS):
    explainer = shap.Explainer(lambda x, k=k: predict_proba(x)[:, k], background, seed=SEED)
    sv = explainer(Xte)
    # show the ORIGINAL feature values (not the standardised ones) in the plots
    shap_expl[t] = shap.Explanation(values=sv.values, base_values=sv.base_values,
                                    data=Xte_raw, feature_names=FEATURES)

for t, ex in shap_expl.items():
    shap.plots.beeswarm(ex, max_display=len(FEATURES), show=False)
    plt.title(f"SHAP summary – {TARGET_NAMES[t]}"); plt.tight_layout()
    plt.savefig(FIG / f"shap_beeswarm_{t}.png", dpi=150, bbox_inches="tight"); plt.close()

    shap.plots.bar(ex, max_display=len(FEATURES), show=False)
    plt.title(f"SHAP global importance – {TARGET_NAMES[t]}"); plt.tight_layout()
    plt.savefig(FIG / f"shap_bar_{t}.png", dpi=150, bbox_inches="tight"); plt.close()

    # dependence plot of the most important feature
    top = FEATURES[np.abs(ex.values).mean(0).argmax()]
    shap.plots.scatter(ex[:, top], show=False)
    plt.title(f"SHAP dependence – {top} → {TARGET_NAMES[t]}"); plt.tight_layout()
    plt.savefig(FIG / f"shap_dependence_{t}_{top}.png", dpi=150, bbox_inches="tight"); plt.close()


# examples for the local explanations (waterfall plots)
def pick(mask, score):
    cand = np.where(mask)[0]
    return int(cand[np.argmax(score[cand])])


examples = {
    "match": pick((Yte[:, 0] == 1) & (Yte[:, 1] == 1), P_te[:, 0] * P_te[:, 1]),
    "she_yes_he_no": pick((Yte[:, 0] == 1) & (Yte[:, 1] == 0), P_te[:, 0] * (1 - P_te[:, 1])),
    "she_no_he_yes": pick((Yte[:, 0] == 0) & (Yte[:, 1] == 1), (1 - P_te[:, 0]) * P_te[:, 1]),
    "worst_error_she": int(np.argmax(np.abs(Yte[:, 0] - P_te[:, 0]))),  # largest error on w_dec
}
print("\nExamples (test index, true labels -> prediction):")
for name, i in examples.items():
    print(f"  {name:16s} #{i:3d}  true (she={int(Yte[i, 0])}, he={int(Yte[i, 1])})  "
          f"pred (she={P_te[i, 0]:.2f}, he={P_te[i, 1]:.2f}, match={P_te[i, 0] * P_te[i, 1]:.2f})")
    for t in TARGETS:
        shap.plots.waterfall(shap_expl[t][i], max_display=len(FEATURES), show=False)
        plt.title(f"{name}: {TARGET_NAMES[t]} (true = {int(Yte[i, TARGETS.index(t)])})")
        plt.savefig(FIG / f"shap_waterfall_{name}_{t}.png", dpi=150, bbox_inches="tight"); plt.close()


# ----------------------------------------------------------------------------
# 5. Gradient saliency (Lab 3)
#    saliency = | d logit / d input |
#    In Lab 3 the gradient of the top-class logit is taken w.r.t. each pixel and
#    the abs value is kept (max over colour channels). Here each "pixel" is a
#    tabular feature and there are no channels, so it is just |gradient|.
#    For a sigmoid output the logit of "no" is minus the logit of "yes", so
#    |gradient| is the same whichever class is predicted.
# ----------------------------------------------------------------------------
def saliency_map(x_np, k):
    """|d logit_k / d x| for every row of x (standardised inputs)."""
    x = torch.as_tensor(x_np, dtype=torch.float32).clone().requires_grad_(True)  # differentiable input
    logits = model(x)  # run model
    logits[:, k].sum().backward()  # backpropagate the logit of output k (rows are independent)
    return x.grad.abs().numpy()  # take abs


print("\nComputing saliency maps...")
saliency = {t: saliency_map(Xte, k) for k, t in enumerate(TARGETS)}

# --- 5a. global importance: mean saliency vs mean |SHAP| (each normalised to sum 1)
rows = []
for t in TARGETS:
    sal = saliency[t].mean(0)
    shp = np.abs(shap_expl[t].values).mean(0)
    for f, a, b in zip(FEATURES, sal / sal.sum(), shp / shp.sum()):
        rows.append({"output": t, "feature": f, "saliency": a, "shap": b})
    rho = spearmanr(sal, shp).statistic
    print(f"  {t}: Spearman(mean saliency, mean |SHAP|) = {rho:.2f}")
glob = pd.DataFrame(rows)
glob.to_csv(RES / "nn_global_importance.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
for ax, t in zip(axes, TARGETS):
    tab = glob[glob.output == t].set_index("feature")[["saliency", "shap"]]
    tab = tab.loc[tab["shap"].sort_values().index]
    tab.columns = ["Gradient saliency (mean |∂logit/∂x|)", "SHAP (mean |SHAP value|)"]
    tab.plot.barh(ax=ax, width=0.8)
    ax.set_title(TARGET_NAMES[t]); ax.set_xlabel("relative importance (sums to 1)"); ax.set_ylabel("")
    ax.legend(fontsize=8, loc="lower right")
fig.suptitle("Global feature importance: gradient saliency vs SHAP")
fig.tight_layout(); fig.savefig(FIG / "saliency_vs_shap_global.png", dpi=150); plt.close(fig)

# --- 5b. local: saliency map of the waterfall examples (heatmap, 'hot' colormap as in Lab 3)
names = list(examples)
fig, axes = plt.subplots(2, 1, figsize=(11, 6))
for ax, (k, t) in zip(axes, enumerate(TARGETS)):
    M = np.stack([saliency[t][examples[n]] for n in names])
    im = ax.imshow(M, cmap=plt.cm.hot, aspect="auto")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), [f"{n} (p={P_te[examples[n], k]:.2f})" for n in names])
    ax.set_title(f"Saliency map – {TARGET_NAMES[t]}")
    fig.colorbar(im, ax=ax, shrink=0.8, label="|∂logit/∂x|")
fig.tight_layout(); fig.savefig(FIG / "saliency_map_examples.png", dpi=150); plt.close(fig)

# --- 5c. saliency map for the whole test set (rows = dates, sorted by predicted probability)
fig, axes = plt.subplots(1, 2, figsize=(12, 7))
for ax, (k, t) in zip(axes, enumerate(TARGETS)):
    order = np.argsort(P_te[:, k])
    im = ax.imshow(saliency[t][order], cmap=plt.cm.hot, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=60, ha="right")
    ax.set_ylabel(f"test dates (sorted by {TARGET_NAMES[t]}, low → high)")
    ax.set_title(f"Saliency map – {TARGET_NAMES[t]}")
    fig.colorbar(im, ax=ax, shrink=0.6, label="|∂logit/∂x|")
fig.tight_layout(); fig.savefig(FIG / "saliency_map_test_set.png", dpi=150); plt.close(fig)

print(f"\nFigures saved to {FIG}")
