from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from knn_tf import build_model

OUT = Path(__file__).resolve().parent / "outputs"

def plot_k_curve(X_train, X_test, y_train, y_test):
    ks = list(range(1, 22, 2))
    scores = []
    for k in ks:
        m = build_model(k)
        m.fit(X_train, y_train)
        scores.append(accuracy_score(y_test, m.predict(X_test)))
    plt.figure(figsize=(7, 4))
    plt.plot(ks, scores, marker="o")
    plt.xlabel("K (number of neighbors)")
    plt.ylabel("Test accuracy")
    plt.title("KNN EEG Eye State: K Curve")
    plt.xticks(ks)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / "01_k_curve.png", dpi=160)
    plt.close()
    # Descriptive comparison only: k=5 is fixed, not selected using the test set.

def evaluate_model(model, X_test, y_test):
    pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print(classification_report(y_test, pred, target_names=["Eyes Open", "Eyes Closed"]))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Eyes Open", "Eyes Closed"], cmap="Blues")
    plt.title("KNN EEG Eye State: Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUT / "02_confusion_matrix.png", dpi=160)
    plt.close()
    pd.DataFrame({"actual": y_test.to_numpy(), "predicted": pred}, index=y_test.index).rename_axis("original_row_index").to_csv(OUT / "predictions.csv")
