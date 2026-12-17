
import json
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)

from src.model import build_model, save_model


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIRECTORY = PROJECT_ROOT / "data"
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs"


# 1. Load prepared datasets
def load_prepared_datasets():

    print("Loading prepared datasets...")

    train_df = pd.read_csv(DATA_DIRECTORY / "train.csv")
    val_df = pd.read_csv(DATA_DIRECTORY / "validation.csv")
    test_df = pd.read_csv(DATA_DIRECTORY / "test.csv")

    return train_df, val_df, test_df


# 2. Train Logistic Regression model
def train_baseline_model(train_df):

    print("\nBuilding TF-IDF + Logistic Regression model...")

    model = build_model()

    print("\nTraining baseline model...")

    model.fit(
        train_df["text"],
        train_df["label"]
    )

    print("Training completed successfully!")

    return model


# 3. Evaluate model
def evaluate_model(model, X, y):

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": round(float(accuracy), 4),
        "macro_precision": round(float(precision), 4),
        "macro_recall": round(float(recall), 4),
        "macro_f1": round(float(f1), 4),
        "predictions": predictions
    }


# 4. Save evaluation results
def save_evaluation_results(results):

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    results_path = OUTPUT_DIRECTORY / "baseline_results.json"

    with open(results_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nEvaluation results saved:", results_path)


# 5. Display evaluation results
def display_results(val_results, test_results, y_test, predictions):

    print("\n========== BASELINE RESULTS ==========")

    print("\nValidation Accuracy:", val_results["accuracy"])
    print("Validation Macro F1:", val_results["macro_f1"])

    print("\nTest Accuracy:", test_results["accuracy"])
    print("Test Precision:", test_results["macro_precision"])
    print("Test Recall:", test_results["macro_recall"])
    print("Test Macro F1:", test_results["macro_f1"])

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))


# 6. Standalone execution
if __name__ == "__main__":

    train_df, val_df, test_df = load_prepared_datasets()

    model = train_baseline_model(train_df)

    print("\nEvaluating validation dataset...")

    val_results = evaluate_model(
        model,
        val_df["text"],
        val_df["label"]
    )

    print("\nEvaluating test dataset...")

    test_results = evaluate_model(
        model,
        test_df["text"],
        test_df["label"]
    )

    save_model(model)

    results = {
        "validation": {
            key: value
            for key, value in val_results.items()
            if key != "predictions"
        },
        "test": {
            key: value
            for key, value in test_results.items()
            if key != "predictions"
        }
    }

    save_evaluation_results(results)

    display_results(
        val_results,
        test_results,
        test_df["label"],
        test_results["predictions"]
    )

    print("\nBaseline training and evaluation completed!")
