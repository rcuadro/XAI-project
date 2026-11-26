"""Compare logistic regression with the MLP saved by nn_explain.py.

Run with python compare_models.py. Figures go to figures/model_comparison/
and the values behind them to results/model_comparison_importance.csv.
"""

from functools import partial

from logistic_reg import (
    ROOT, RESULTS, TARGETS, TARGET_NAMES, fit_logistic, importance_table, load_data,
    logistic_probabilities, metrics_table, probability_shap, save_figure,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from numpy._core.multiarray import _reconstruct
from scipy.stats import spearmanr
from torch import nn

FIG = ROOT / "figures" / "model_comparison"
MODEL_NAMES = ("Logistic regression", "MLP")
COLORS = ("#27798a", "#ae4e32")


def load_mlp(data):
    path = ROOT / "models" / "mlp.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Run nn_explain.py to generate {path}.")
    # The existing checkpoint stores the fitted scaler as NumPy arrays.
    with torch.serialization.safe_globals(
        [np.ndarray, np.dtype, np.dtypes.Float64DType, _reconstruct],
    ):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint["features"] != data.features or not (
        np.allclose(checkpoint["scaler_mean"], data.scaler.mean_)
        and np.allclose(checkpoint["scaler_scale"], data.scaler.scale_)
    ):
        raise ValueError("MLP features or scaling differ from this split. Rerun nn_explain.py.")

    layers = []
    width = len(data.features)
    for units in checkpoint["hidden"]:
        # Identity keeps the checkpoint's layer indices and matches dropout in eval mode.
        layers.extend([nn.Linear(width, units), nn.ReLU(), nn.Identity()])
        width = units
    layers.append(nn.Linear(width, len(TARGETS)))
    model = nn.Sequential(*layers)
    model.load_state_dict({
        name.removeprefix("net."): value for name, value in checkpoint["state_dict"].items()
    })
    return model.eval()


@torch.inference_mode()
def mlp_probabilities(model, inputs):
    return model(torch.as_tensor(inputs, dtype=torch.float32)).sigmoid().numpy()


def mlp_mean_gradients(model, inputs):
    features = torch.tensor(inputs, dtype=torch.float32, requires_grad=True)
    logits = model(features)
    return np.stack([
        torch.autograd.grad(logits[:, index].sum(), features, retain_graph=index < len(TARGETS) - 1)[0]
        .abs().mean(dim=0).numpy()
        for index in range(len(TARGETS))
    ])


def plot_comparison(importance, column, title, filename):
    figure, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, layout="constrained")
    for axis, target in zip(axes, TARGETS):
        values = importance.loc[importance.output == target].pivot(
            index="feature", columns="model", values=column,
        )[list(MODEL_NAMES)]
        values = values.loc[values.mean(axis=1).sort_values().index]
        rho = spearmanr(values[MODEL_NAMES[0]], values[MODEL_NAMES[1]]).statistic
        (100 * values).plot.barh(ax=axis, width=0.8, color=COLORS, legend=False)
        axis.set(
            title=f"{TARGET_NAMES[target]} · rank correlation {rho:.2f}",
            xlabel="Share of total importance (%)",
            ylabel="",
        )
    axes[0].legend(loc="lower right")
    figure.suptitle(title)
    save_figure(FIG / filename, figure)


def main():
    torch.set_num_threads(1)
    data = load_data()
    mlp = load_mlp(data)
    logistic = fit_logistic(data.Xtr, data.Ytr)
    predictors = (
        partial(logistic_probabilities, logistic),
        partial(mlp_probabilities, mlp),
    )
    gradients = (
        np.stack([np.abs(model.coef_[0]) for model in logistic]),
        mlp_mean_gradients(mlp, data.Xte),
    )

    tables = []
    for name, predict, gradient in zip(MODEL_NAMES, predictors, gradients):
        print(f"Calculating probability SHAP for {name}", flush=True)
        explanations = probability_shap(predict, data)
        tables.append(importance_table(explanations, gradient, data.features).assign(model=name))
    importance = pd.concat(tables, ignore_index=True)

    FIG.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    importance.to_csv(RESULTS / "model_comparison_importance.csv", index=False)
    metrics = pd.concat([
        metrics_table(predict, data).assign(model=name)
        for name, predict in zip(MODEL_NAMES, predictors)
    ], ignore_index=True)
    metrics.to_csv(RESULTS / "model_comparison_metrics.csv", index=False)
    plot_comparison(importance, "shap_share", "Global importance · mean absolute probability SHAP",
                    "shap_importance_comparison.png")
    plot_comparison(importance, "gradient_share", "Global importance · mean absolute logit gradient",
                    "gradient_importance_comparison.png")
    print(metrics.loc[metrics.split == "test"].round(3).to_string(index=False))
    print(f"Figures saved to {FIG}")


if __name__ == "__main__":
    main()
