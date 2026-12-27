import os
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from config import CSV_DIR, MODEL_DIR, N_FOLDS, SEED
from preprocess import block_folds, load_clean

def baseline_tree():
    return DecisionTreeClassifier(random_state=SEED)

def main():
    x, label = load_clean()
    rows = []
    for i, (train, test) in enumerate(block_folds(label, N_FOLDS), start=1):
        tree = baseline_tree().fit(x.iloc[train], label.iloc[train])
        rows.append({"fold": i, "train_rows": len(train), "test_rows": len(test),
                     "train_error": 1 - tree.score(x.iloc[train], label.iloc[train]),
                     "test_error": 1 - tree.score(x.iloc[test], label.iloc[test]),
                     "depth": tree.get_depth(), "leaves": tree.get_n_leaves()})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(os.path.join(CSV_DIR, "05_baseline_folds.csv"), index=False)
    print(table.to_string(index=False))
    print(f"เฉลี่ย: train error {table['train_error'].mean():.3f} | test error {table['test_error'].mean():.3f}")

    joblib.dump(baseline_tree().fit(x, label), os.path.join(MODEL_DIR, "dt_base.pkl"))

if __name__ == "__main__":
    main()