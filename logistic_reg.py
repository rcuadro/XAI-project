"""Train and explain two logistic regressions on the clean speed dating data.

Run with python logistic_reg.py. Figures go to figures/logistic_reg/ and
tables go to results/. The split and scaling match nn_explain.py.
"""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures" / "logistic_reg"
RESULTS = ROOT / "results"
SEED = 0
TARGETS = ("w_dec", "m_dec")
TARGET_NAMES = {"w_dec": "P(she says yes)", "m_dec": "P(he says yes)"}


@dataclass
class DatingData:
    features: list[str]
    scaler: StandardScaler
    Xtr: np.ndarray
    Xva: np.ndarray
    Xte: np.ndarray
    Ytr: np.ndarray
    Yva: np.ndarray
    Yte: np.ndarray
    Xte_raw: np.ndarray


def load_data():
    frame = pd.read_csv(ROOT / "data" / "speed_dating_clean.csv")
    features = [column for column in frame if column not in TARGETS]
    raw = frame[features].to_numpy(dtype=np.float32)
    labels = frame[list(TARGETS)].to_numpy(dtype=np.float32)
    strata = 2 * labels[:, 0] + labels[:, 1]
    development, test = train_test_split(
        np.arange(len(frame)), test_size=0.2, random_state=SEED, stratify=strata,
    )
    train, validation = train_test_split(
        development, test_size=0.2, random_state=SEED, stratify=strata[development],
    )
    scaler = StandardScaler().fit(raw[train])
    inputs = scaler.transform(raw).astype(np.float32)
    return DatingData(
        features, scaler, inputs[train], inputs[validation], inputs[test],
        labels[train], labels[validation], labels[test], raw[test],
    )


def fit_logistic(inputs, labels):
    return [
        LogisticRegression(max_iter=1000).fit(inputs, target)
        for target in labels.T
    ]


def logistic_probabilities(models, inputs):
    return np.column_stack([model.predict_proba(inputs)[:, 1] for model in models])


def probability_shap(predict, data):
    """Explain both probabilities with the same permutation budget as the MLP."""
    background = shap.sample(data.Xtr, 100, random_state=SEED)
    with threadpool_limits(limits=1, user_api="blas"):
        explainer = shap.Explainer(predict, background, algorithm="permutation", seed=SEED)
        values = explainer(data.Xte, max_evals=500, silent=True)
    return {
        target: shap.Explanation(
            values=values.values[:, :, index],
            base_values=values.base_values[:, index],
            data=data.Xte_raw,
            feature_names=data.features,
        )
        for index, target in enumerate(TARGETS)
    }


def importance_table(explanations, mean_gradients, features):
    tables = []
    for index, target in enumerate(TARGETS):
        shap_values = np.abs(explanations[target].values).mean(axis=0)
        gradient = mean_gradients[index]
        tables.append(pd.DataFrame({
            "output": target,
            "feature": features,
            "mean_abs_shap": shap_values,
            "mean_abs_gradient": gradient,
            "shap_share": shap_values / shap_values.sum(),
            "gradient_share": gradient / gradient.sum(),
        }))
    return pd.concat(tables, ignore_index=True)


def save_figure(path, figure=None):
    figure = plt.gcf() if figure is None else figure
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_learning_curve(data):
    # For the convex logistic model, vary training-set size and reuse validation.
    sizes = [round(len(data.Xtr) * fraction) for fraction in (0.1, 0.25, 0.5, 0.75, 1)]
    strata = 2 * data.Ytr[:, 0] + data.Ytr[:, 1]
    losses = []
    for size in sizes:
        rows = np.arange(len(data.Xtr))
        if size < len(rows):
            rows, _ = train_test_split(rows, train_size=size, random_state=SEED, stratify=strata)
        scaler = StandardScaler().fit(data.Xtr[rows])
        train = scaler.transform(data.Xtr[rows])
        validation = scaler.transform(data.Xva)
        models = fit_logistic(train, data.Ytr[rows])
        p_train = logistic_probabilities(models, train)
        p_val = logistic_probabilities(models, validation)
        losses.append([
            [log_loss(data.Ytr[rows, index], p_train[:, index]),
             log_loss(data.Yva[:, index], p_val[:, index])]
            for index in range(len(TARGETS))
        ])

    losses = np.asarray(losses)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for index, (axis, target) in enumerate(zip(axes, TARGETS)):
        axis.plot(sizes, losses[:, index], marker="o", label=["Training", "Validation"])
        axis.set(title=TARGET_NAMES[target], xlabel="Training dates", ylabel="Log loss")
        axis.legend()
    save_figure(FIG / "learning_curve.png", figure)


def plot_shap(explanations, examples, labels):
    for index, (target, explanation) in enumerate(explanations.items()):
        count = len(explanation.feature_names)
        title = TARGET_NAMES[target]
        for kind, plot in (("beeswarm", shap.plots.beeswarm), ("bar", shap.plots.bar)):
            plot(explanation, max_display=count, show=False)
            plt.title(f"SHAP {kind} · {title}")
            save_figure(FIG / f"shap_{kind}_{target}.png")

        top = explanation.feature_names[np.abs(explanation.values).mean(axis=0).argmax()]
        shap.plots.scatter(explanation[:, top], show=False)
        plt.title(f"SHAP dependence · {top} · {title}")
        save_figure(FIG / f"shap_dependence_{target}_{top}.png")

        for name, row in examples.items():
            shap.plots.waterfall(explanation[row], max_display=count, show=False)
            plt.title(f"{name} · {title} · observed {int(labels[row, index])}")
            save_figure(FIG / f"shap_waterfall_{name}_{target}.png")


def plot_coefficients(coefficients, features):
    figure, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    for index, (axis, target) in enumerate(zip(axes, TARGETS)):
        values = pd.Series(coefficients[index], index=features).sort_values()
        axis.barh(values.index, values, color=np.where(values >= 0, "#27798a", "#ae4e32"))
        axis.axvline(0, color="0.3", linewidth=0.8)
        axis.set(title=TARGET_NAMES[target], xlabel="Signed logit coefficient per training SD")
    save_figure(FIG / "coefficients.png", figure)


def plot_saliency(importance, mean_gradients, probabilities, examples, features):
    figure, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for axis, target in zip(axes, TARGETS):
        values = importance.loc[importance.output == target].set_index("feature")
        values = values[["gradient_share", "shap_share"]].sort_values("shap_share")
        values.rename(columns={"gradient_share": "Gradient", "shap_share": "SHAP"}).plot.barh(ax=axis)
        axis.set(title=TARGET_NAMES[target], xlabel="Share of total importance", ylabel="")
    save_figure(FIG / "saliency_vs_shap_global.png", figure)

    # A logistic logit's absolute gradient is the same for every standardized row.
    for name, is_local in (("examples", True), ("test_set", False)):
        figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for index, (axis, target) in enumerate(zip(axes, TARGETS)):
            if is_local:
                order = list(examples.values())
                axis.set_yticks(range(len(order)), [
                    f"{label} ({probabilities[row, index]:.2f})"
                    for label, row in examples.items()
                ])
            else:
                order = np.argsort(probabilities[:, index])
                axis.set_ylabel("Test dates, sorted by predicted probability")
            matrix = np.broadcast_to(mean_gradients[index], (len(order), len(features)))
            image = axis.imshow(matrix, cmap="hot", aspect="auto", interpolation="nearest")
            axis.set_xticks(range(len(features)), features, rotation=55, ha="right")
            axis.set_title(TARGET_NAMES[target])
            figure.colorbar(image, ax=axis, label="Absolute logit gradient")
        save_figure(FIG / f"saliency_map_{name}.png", figure)


def local_examples(labels, probabilities):
    she, he = labels.T
    p_she, p_he = probabilities.T
    examples = {}
    for name, mask, score in (
        ("match", (she == 1) & (he == 1), p_she * p_he),
        ("she_yes_he_no", (she == 1) & (he == 0), p_she * (1 - p_he)),
        ("she_no_he_yes", (she == 0) & (he == 1), (1 - p_she) * p_he),
    ):
        rows = np.flatnonzero(mask)
        if rows.size:
            examples[name] = rows[score[rows].argmax()]
    examples["worst_error_she"] = np.abs(she - p_she).argmax()
    return examples


def metrics_table(predict, data):
    rows = []
    for split, inputs, labels in (
        ("train", data.Xtr, data.Ytr), ("validation", data.Xva, data.Yva), ("test", data.Xte, data.Yte),
    ):
        probabilities = predict(inputs)
        for index, target in enumerate(TARGETS):
            y, p = labels[:, index], probabilities[:, index]
            rows.append({
                "split": split, "output": target, "ap": average_precision_score(y, p),
                "roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, p > 0.5),
                "log_loss": log_loss(y, p),
            })
    return pd.DataFrame(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    data = load_data()
    models = fit_logistic(data.Xtr, data.Ytr)
    predict = partial(logistic_probabilities, models)
    coefficients = np.stack([model.coef_[0] for model in models])
    gradients = np.abs(coefficients)
    probabilities = predict(data.Xte)
    examples = local_examples(data.Yte, probabilities)

    print("Calculating probability SHAP for logistic regression", flush=True)
    explanations = probability_shap(predict, data)
    importance = importance_table(explanations, gradients, data.features)
    importance.to_csv(RESULTS / "logistic_global_importance.csv", index=False)
    metrics = metrics_table(predict, data)
    metrics.to_csv(RESULTS / "logistic_metrics.csv", index=False)

    plot_coefficients(coefficients, data.features)
    plot_learning_curve(data)
    plot_shap(explanations, examples, data.Yte)
    plot_saliency(importance, gradients, probabilities, examples, data.features)
    print(metrics.round(3).to_string(index=False))
    print(f"Figures saved to {FIG}")


if __name__ == "__main__":
    main()
