import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from config import CLASSES, COLORS, CSV_DIR, N_FOLDS, PLOT_DIR, SEED
from decisiontree import baseline_tree
from finetune import tune
from preprocess import block_folds, load_clean

TUNED = "Decision Tree, tuned"
BOUNDARY_FEATURES = ["IBI_variation", "RR_jump"]

def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

def cross_test(x, label):
    makers = {
        "Majority guess": lambda a, b: DummyClassifier().fit(a, b),
        "Logistic Regression": lambda a, b: logistic().fit(a, b),
        "Decision Tree, baseline": lambda a, b: baseline_tree().fit(a, b),
        TUNED: lambda a, b: tune(a, b).best_estimator_,
    }
    predict = {name: np.empty(len(label), dtype=object) for name in makers}
    train_score = {name: [] for name in makers}
    tree_size = {name: [] for name in makers}
    importance = []
    for train, test in block_folds(label, N_FOLDS):
        x_train, y_train, x_test, y_test = x.iloc[train], label.iloc[train], x.iloc[test], label.iloc[test]
        for name, make in makers.items():
            model = make(x_train, y_train)
            predict[name][test] = model.predict(x_test)
            train_score[name].append(model.score(x_train, y_train))
            if isinstance(model, DecisionTreeClassifier):
                tree_size[name].append([model.get_depth(), model.get_n_leaves()])
        importance.append(permutation_importance(model, x_test, y_test, n_repeats=20,
                                                 random_state=SEED).importances_mean)
    return predict, train_score, tree_size, pd.Series(np.mean(importance, axis=0), index=x.columns).sort_values()

def plot_compare(table):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    models = table[table["model"] != "Majority guess"]
    x = np.arange(4)
    for i, (color, (_, row)) in enumerate(zip(["#878787", "#AFA9EC", "#534AB7"], models.iterrows())):
        bars = ax.bar(x + (i - 1) * 0.27, row[["accuracy", "precision", "recall", "f1_macro"]].astype(float),
                      width=0.25, color=color, label=row["model"])
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.axhline(0.25, color="gray", linestyle="--", label="Random guess")
    ax.set(title="Model comparison (test data)", ylabel="Score", ylim=(0, 1), xticks=x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1 (macro)"])
    ax.legend(ncols=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "07_compare_models.png"), dpi=130)
    plt.close(fig)

def plot_confusion(label, predict):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, name in zip(axes, ("Logistic Regression", TUNED)):
        percent = confusion_matrix(label, predict[name], labels=CLASSES, normalize="true") * 100
        ConfusionMatrixDisplay(percent, display_labels=CLASSES).plot(cmap="Blues", values_format=".1f",
                                                                     colorbar=False, ax=ax)
        ax.set_title(f"{name} (% of true class)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "07_confusion_matrix.png"), dpi=130)
    plt.close(fig)

def plot_boundary(x, label):
    x2 = x[BOUNDARY_FEATURES]
    code = label.map({name: i for i, name in enumerate(CLASSES)})
    limit = x2.quantile(0.97)
    grid_x, grid_y = np.meshgrid(np.linspace(-0.02, limit.iloc[0], 400), np.linspace(-0.02, limit.iloc[1], 400))
    grid = pd.DataFrame(np.c_[grid_x.ravel(), grid_y.ravel()], columns=BOUNDARY_FEATURES)
    jitter = np.random.default_rng(SEED).uniform(-0.008, 0.008, x2.shape)      # กันจุดทับกัน
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    result = {}
    models = {"Logistic Regression (straight lines)": logistic(),
              "Decision Tree, depth 4 (steps)": DecisionTreeClassifier(max_depth=4, random_state=SEED)}
    for ax, (name, model) in zip(axes, models.items()):
        result[name] = np.mean([model.fit(x2.iloc[a], code.iloc[a]).score(x2.iloc[b], code.iloc[b])
                                for a, b in block_folds(label, N_FOLDS)])
        area = model.fit(x2, code).predict(grid).reshape(grid_x.shape)
        ax.contourf(grid_x, grid_y, area, levels=[-0.5, 0.5, 1.5, 2.5, 3.5], cmap=ListedColormap(COLORS), alpha=0.25)
        for i, (group, color) in enumerate(zip(CLASSES, COLORS)):
            pick = (code == i).to_numpy()
            ax.scatter(x2.iloc[pick, 0] + jitter[pick, 0], x2.iloc[pick, 1] + jitter[pick, 1],
                       s=9, color=color, label=group)
        ax.set(title=f"{name}\ntest accuracy {result[name]:.3f}", xlabel=BOUNDARY_FEATURES[0],
               xlim=(-0.02, limit.iloc[0]), ylim=(-0.02, limit.iloc[1]))
    axes[0].set_ylabel(BOUNDARY_FEATURES[1])
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "07_decision_boundary.png"), dpi=130)
    plt.close(fig)

def main():
    x, label = load_clean()
    predict, train_score, tree_size, importance = cross_test(x, label)

    rows = []
    for name, guess in predict.items():
        guess = predict[name] = guess.astype(str)
        precision, recall, f1, _ = precision_recall_fscore_support(label, guess, average="macro", zero_division=0)
        rows.append({"model": name, "train_accuracy": np.mean(train_score[name]),
                     "accuracy": accuracy_score(label, guess), "precision": precision, "recall": recall, "f1_macro": f1})
        if tree_size[name]:
            rows[-1]["depth"], rows[-1]["leaves"] = np.mean(tree_size[name], axis=0).round()
    table = pd.DataFrame(rows).round(3)
    table.to_csv(os.path.join(CSV_DIR, "07_compare_models.csv"), index=False)
    print(table.to_string(index=False))

    report = pd.DataFrame(classification_report(label, predict[TUNED], labels=CLASSES, output_dict=True)).T
    report.loc[CLASSES].round(3).to_csv(os.path.join(CSV_DIR, "07_report_tuned.csv"))
    print(report.loc[CLASSES].round(3).to_string())
    counts = pd.DataFrame(confusion_matrix(label, predict[TUNED], labels=CLASSES), index=CLASSES, columns=CLASSES)
    counts.to_csv(os.path.join(CSV_DIR, "07_confusion_tuned.csv"))
    print("แถว = เฉลย, คอลัมน์ = ที่ทาย\n", counts.to_string())
    importance[::-1].round(4).to_csv(os.path.join(CSV_DIR, "07_importance.csv"), header=["accuracy_drop"])

    answers = pd.DataFrame({"actual": label, "predicted": predict[TUNED]})
    answers["correct"] = answers["actual"] == answers["predicted"]
    answers.to_csv(os.path.join(CSV_DIR, "07_predictions_tuned.csv"), index_label="row")

    plot_compare(table)
    plot_confusion(label, predict)
    plot_boundary(x, label)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(importance.index, importance, color="#534AB7")
    ax.set(title="Feature importance (tuned)", xlabel="Accuracy drop when the feature is shuffled")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "07_feature_importance.png"), dpi=130)
    plt.close(fig)

if __name__ == "__main__":
    main()