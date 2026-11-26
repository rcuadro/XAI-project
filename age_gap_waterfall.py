"""
SHAP waterfall of the date with the LARGEST age gap in which the YOUNGER person said yes.

The waterfall explains the younger person's "yes" (their output of the MLP), so it
shows, from the older person's point of view, what made the younger one say yes.

Needs the model trained by nn_explain.py (models/mlp.pt).
Run (conda env `pytorch_gpu`):
    python age_gap_waterfall.py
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
from sklearn.model_selection import train_test_split

SEED = 0
N_BACKGROUND = 100
ROOT = Path(__file__).parent
TARGETS = ["w_dec", "m_dec"]
RATING_NAMES = {"attr": "attractive", "sinc": "sincere", "intel": "intelligent",
                "fun": "fun", "amb": "ambitious", "shar": "shared interests"}

# ----------------------------------------------------------------------------
# Data and model (same split / scaler / background as nn_explain.py)
# ----------------------------------------------------------------------------
df = pd.read_csv(ROOT / "data" / "speed_dating_clean.csv")
FEATURES = [c for c in df.columns if c not in TARGETS]
X_raw = df[FEATURES].values.astype(np.float32)
Y = df[TARGETS].values

strat = Y[:, 0] * 2 + Y[:, 1]
idx_trval, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=strat)
idx_tr, _ = train_test_split(idx_trval, test_size=0.2, random_state=SEED, stratify=strat[idx_trval])

ckpt = torch.load(ROOT / "models" / "mlp.pt", weights_only=False)
assert ckpt["features"] == FEATURES
X = ((X_raw - ckpt["scaler_mean"]) / ckpt["scaler_scale"]).astype(np.float32)


class MLP(nn.Module):  # same architecture as in nn_explain.py (dropout is off in eval mode)
    def __init__(self, n_in, hidden):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.0)]
            d = h
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


model = MLP(len(FEATURES), ckpt["hidden"])
model.load_state_dict(ckpt["state_dict"])
model.eval()


def predict_proba(x_np):
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(x_np, dtype=torch.float32))).numpy()


# ----------------------------------------------------------------------------
# Find the date: largest |age_diff| where the younger person said yes
#   age_diff = his age - her age  ->  > 0: he is older, < 0: she is older
# ----------------------------------------------------------------------------
he_older = df["age_diff"] > 0
she_older = df["age_diff"] < 0
younger_said_yes = (he_older & (df["w_dec"] == 1)) | (she_older & (df["m_dec"] == 1))
i = int(df.loc[younger_said_yes, "age_diff"].abs().idxmax())

gap = df.loc[i, "age_diff"]
if gap > 0:
    older, younger, k, prefix = "he", "she", 0, "w_"  # her "yes"; w_* = how she rated him
else:
    older, younger, k, prefix = "she", "he", 1, "m_"  # his "yes"; m_* = how he rated her
t = TARGETS[k]
split = "train" if i in idx_tr else ("test" if i in idx_te else "validation")
p = predict_proba(X[i:i + 1])[0]

print(f"Date #{i} ({split} set)")
print(f"  age difference: {abs(gap):.0f} years ({older} is older, age_diff = {gap:+.0f})")
print(f"  decisions: she = {'yes' if df.loc[i, 'w_dec'] else 'no'}, he = {'yes' if df.loc[i, 'm_dec'] else 'no'}")
print(f"  model: P(she says yes) = {p[0]:.2f}, P(he says yes) = {p[1]:.2f}")


# readable labels: who rates whom
def label(f):
    if f[:2] in ("w_", "m_") and f[2:] in RATING_NAMES:
        rater, rated = ("she", "him") if f.startswith("w_") else ("he", "her")
        return f"{rater} rates {rated}: {RATING_NAMES[f[2:]]}"
    return {"age_diff": "age_diff (his - her age)", "samerace": "same race",
            "int_corr": "interests correlation"}[f]


# ----------------------------------------------------------------------------
# SHAP waterfall of the younger person's "yes"
# ----------------------------------------------------------------------------
background = shap.sample(X[idx_tr], N_BACKGROUND, random_state=SEED)
explainer = shap.Explainer(lambda x: predict_proba(x)[:, k], background, seed=SEED)
sv = explainer(X[i:i + 1])
expl = shap.Explanation(values=sv.values[0], base_values=sv.base_values[0], data=X_raw[i],
                        feature_names=[label(f) for f in FEATURES])

shap.plots.waterfall(expl, max_display=len(FEATURES), show=False)
plt.title(f"Largest age gap with a 'yes' from the younger person: {abs(gap):.0f} years\n"
          f"{older} is older; explaining P({younger} says yes) = {p[k]:.2f} (true = yes)", fontsize=11)
out = ROOT / "figures" / "nn" / "age_gap_waterfall.png"
plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()

top = pd.Series(sv.values[0], index=FEATURES).sort_values(key=abs, ascending=False).head(4)
print(f"\nTop contributions to P({younger} says yes):")
for f, v in top.items():
    print(f"  {label(f):40s} = {df.loc[i, f]:g}   SHAP {v:+.3f}")
print(f"\nSaved to {out}")
