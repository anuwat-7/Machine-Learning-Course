import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from config import CSV_DIR, MODEL_DIR, N_FOLDS, PLOT_DIR, SEED
from preprocess import block_folds, load_clean

PARAM_GRID = {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 5, 10, 20],
              "criterion": ["gini", "entropy"]}

def tune(x, label):
    folds = block_folds(label.reset_index(drop=True), 4)
    search = GridSearchCV(DecisionTreeClassifier(random_state=SEED), PARAM_GRID, cv=folds, scoring="accuracy")
    return search.fit(x, label)

def plot_depth_curve(x, label):
    depths, scores = range(1, 21), []
    for depth in depths:
        fold_scores = []
        for train, test in block_folds(label, N_FOLDS):
            tree = DecisionTreeClassifier(max_depth=depth, random_state=SEED).fit(x.iloc[train], label.iloc[train])
            fold_scores.append([tree.score(x.iloc[train], label.iloc[train]),
                                tree.score(x.iloc[test], label.iloc[test])])
        scores.append(np.mean(fold_scores, axis=0))
    scores = np.array(scores)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(depths, scores[:, 0], "o-", color="#D85A30", label="Train")
    ax.plot(depths, scores[:, 1], "s-", color="#534AB7", label="Test")
    ax.set(title="Accuracy vs max_depth", xlabel="max_depth", ylabel="Accuracy", xticks=range(2, 21, 2))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "06_depth_curve.png"), dpi=130)
    plt.close(fig)

def plot_small_tree(x, label):
    tree = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(x, label)
    fig, ax = plt.subplots(figsize=(15, 6.5))
    plot_tree(tree, feature_names=list(x.columns), class_names=list(tree.classes_), filled=True,
              rounded=True, impurity=False, fontsize=8, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "06_small_tree.png"), dpi=130)
    plt.close(fig)

def main():
    x, label = load_clean()
    search = tune(x, label)
    table = pd.DataFrame([{**params, "cv_accuracy": score} for params, score in
                          zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])])
    table["max_depth"] = [str(p["max_depth"]) for p in search.cv_results_["params"]]
    table = table.sort_values("cv_accuracy", ascending=False).round(3)
    table.to_csv(os.path.join(CSV_DIR, "06_tuning.csv"), index=False)
    for name in PARAM_GRID:
        print(table.groupby(name, sort=False)["cv_accuracy"].max().to_dict(), "<-", name)
    print("ค่าที่ดีที่สุด:", search.best_params_, "| CV accuracy", round(search.best_score_, 3))
    joblib.dump(search.best_estimator_, os.path.join(MODEL_DIR, "dt_best.pkl"))
    plot_depth_curve(x, label)
    plot_small_tree(x, label)

if __name__ == "__main__":
    main()