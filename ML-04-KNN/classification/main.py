from data_loader import load_data
from knn_tf import build_model
from evaluate import plot_k_curve, evaluate_model
from compare_models import run_comparison

def main():
    df, (X_train, X_test, y_train, y_test) = load_data()
    print("Dataset:", df.shape)
    print("Class distribution:", df["eyeDetection"].value_counts().sort_index().to_dict())
    print("Train:", len(X_train), "Test:", len(X_test))
    model = build_model(k=5)
    model.fit(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    plot_k_curve(X_train, X_test, y_train, y_test)
    run_comparison()
    print("Saved outputs to classification/outputs/")

if __name__ == "__main__":
    main()
