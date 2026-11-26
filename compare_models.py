"""Compare logistic regression with the MLP saved by nn_explain.py.

Run with python compare_models.py. Figures in figures/model_comparison/ compare
mean absolute logit gradients and the response to attractiveness (ICE and PDP).
Gradient values are saved to results/model_comparison_importance.csv.
"""

from functools import partial

from logistic_reg import (
    ROOT, RESULTS, SEED, TARGETS, TARGET_NAMES, fit_logistic, gradient_importance_table, load_data,
    logistic_probabilities, metrics_table, save_figure,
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


def plot_comparison(importance):
    figure, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, layout="constrained")
    for axis, target in zip(axes, TARGETS):
        values = importance.loc[importance.output == target].pivot(
            index="feature", columns="model", values="gradient_share",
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
    figure.suptitle("Global importance · mean absolute logit gradient")
    save_figure(FIG / "gradient_importance_comparison.png", figure)


def plot_attractiveness_ice(data, predictors):
    scores = np.arange(1, 11)
    n_dates = len(data.Xva)
    examples = np.random.default_rng(SEED).choice(n_dates, size=min(16, n_dates), replace=False)
    panels = (("w_attr", "She rates him"), ("m_attr", "He rates her"))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")

    for target, (axis, (feature, title)) in enumerate(zip(axes, panels)):
        column = data.features.index(feature)
        inputs = np.repeat(data.Xva[None, :, :], len(scores), axis=0)
        standardized = (scores - data.scaler.mean_[column]) / data.scaler.scale_[column]
        inputs[:, :, column] = standardized[:, None]
        flat_inputs = inputs.reshape(-1, len(data.features))

        probabilities_by_model = [
            predict(flat_inputs)[:, target].reshape(len(scores), n_dates) for predict in predictors
        ]
        for probabilities, color in zip(probabilities_by_model, COLORS):
            axis.plot(scores, probabilities[:, examples] * 100, color=color, alpha=0.17, linewidth=0.9)
        for name, probabilities, color, style in zip(MODEL_NAMES, probabilities_by_model, COLORS, ("-", "--")):
            axis.plot(scores, probabilities.mean(axis=1) * 100, color=color,
                      linestyle=style, linewidth=2.6, label=name)

        axis.set(title=f"{title} · {feature}", xlabel="Attractiveness rating", xticks=scores, ylim=(0, 100))
        axis.grid(alpha=0.22)

    axes[0].set_ylabel("Predicted probability of saying yes (%)")
    axes[0].legend(loc="upper left", title="Thick lines: PDP", frameon=False)
    figure.suptitle("Attractiveness and willingness to have a second date")
    figure.supxlabel(f"Thin lines: {len(examples)} individual validation dates (ICE). "
                     f"PDP averages over all {n_dates} validation dates.", fontsize=10)
    save_figure(FIG / "ice_attractiveness_comparison.png", figure)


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

    importance = pd.concat([
        gradient_importance_table(gradient, data.features).assign(model=name)
        for name, gradient in zip(MODEL_NAMES, gradients)
    ], ignore_index=True)

    FIG.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    importance.to_csv(RESULTS / "model_comparison_importance.csv", index=False)
    metrics = pd.concat([
        metrics_table(predict, data).assign(model=name)
        for name, predict in zip(MODEL_NAMES, predictors)
    ], ignore_index=True)
    metrics.to_csv(RESULTS / "model_comparison_metrics.csv", index=False)
    plot_comparison(importance)
    plot_attractiveness_ice(data, predictors)
    print(metrics.loc[metrics.split == "test"].round(3).to_string(index=False))
    print(f"Figures saved to {FIG}")


if __name__ == "__main__":
    main()
