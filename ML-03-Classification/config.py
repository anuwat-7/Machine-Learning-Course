import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(ROOT, "data", "ECGCvdata.csv")
CSV_DIR = os.path.join(ROOT, "result_csv")
PLOT_DIR = os.path.join(ROOT, "result_plot")
MODEL_DIR = os.path.join(ROOT, "model")
for folder in (CSV_DIR, PLOT_DIR, MODEL_DIR):
    os.makedirs(folder, exist_ok=True)

SEED = 42
N_FOLDS = 5
LABEL = "ECG_signal"
CLASSES = ["NSR", "ARR", "AFF", "CHF"]
COLORS = ["#1D9E75", "#534AB7", "#BA7517", "#D85A30"]