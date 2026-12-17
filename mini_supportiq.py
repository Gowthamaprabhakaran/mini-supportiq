
import subprocess
import sys
from pathlib import Path

from src.data_pipeline import (
    create_data_directory,
    load_dataset_data,
    clean_data,
    split_dataset,
    save_dataset,
    display_dataset_info
)

from src.train import (
    load_prepared_datasets,
    train_baseline_model,
    evaluate_model,
    save_evaluation_results,
    display_results
)

from src.model import save_model

from src.predictor import (
    load_distilbert_model,
    predict_customer_query,
    get_top_predictions
)


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIRECTORY = PROJECT_ROOT / "data"


# 1. Complete data preparation
def run_data_preparation():

    print("\n========== DATA PREPARATION ==========")

    create_data_directory()

    train_df, test_df = load_dataset_data()

    print("\nOriginal training records:", len(train_df))
    print("Original testing records:", len(test_df))

    train_df = clean_data(train_df)
    test_df = clean_data(test_df)

    print(
        "\nDuplicate training enquiries:",
        train_df["text"].duplicated().sum()
    )

    print(
        "Duplicate testing enquiries:",
        test_df["text"].duplicated().sum()
    )

    train_data, val_data = split_dataset(train_df)

    save_dataset(train_data, val_data, test_df)

    display_dataset_info(train_data, val_data, test_df)

    print("\nData preparation completed successfully!")


# 2. Complete baseline training
def run_baseline_training():

    print("\n========== BASELINE MODEL TRAINING ==========")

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

    # Save trained model
    save_model(model)

    # Save evaluation results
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

    # Display results
    display_results(
        val_results,
        test_results,
        test_df["label"],
        test_results["predictions"]
    )

    print("\nBaseline training completed successfully!")


# 3. Complete data and baseline pipeline
def run_complete_pipeline():

    try:
        run_data_preparation()
        run_baseline_training()

        print("\n========================================")
        print("COMPLETE PIPELINE EXECUTED SUCCESSFULLY!")
        print("========================================")

    except Exception as error:
        print("\nPipeline execution failed!")
        print("Error:", error)


# 4. DistilBERT customer prediction
def run_customer_prediction():

    print("\n========== CUSTOMER INTENT PREDICTION ==========")

    try:
        tokenizer, model, intent_mapping = load_distilbert_model()

        print("\nEnter 'exit' to return to the main menu.")

        while True:

            query = input("\nEnter customer query: ").strip()

            if query.lower() == "exit":
                break

            if not query:
                print("Please enter a valid customer query.")
                continue

            result = predict_customer_query(
                query,
                tokenizer,
                model,
                intent_mapping
            )

            print("\nPrediction Result")
            print("-------------------------")
            print("Predicted Intent:", result["predicted_intent"])
            print("Confidence:", str(result["confidence"]) + "%")
            print("Status:", result["status"])

            print("\nTop 3 Predictions")

            top_predictions = get_top_predictions(
                query,
                tokenizer,
                model,
                intent_mapping
            )

            for index, prediction in enumerate(
                top_predictions, start=1
            ):
                print(
                    f'{index}. {prediction["intent"]} '
                    f'- {prediction["confidence"]}%'
                )

    except Exception as error:
        print("\nPrediction failed!")
        print("Error:", error)


# 5. Launch Streamlit application

def launch_streamlit_app():

    print("\n========== STREAMLIT APPLICATION ==========")

    print("Launching Mini-SupportIQ Streamlit application...")

    print("\nInstructions:")
    print("1. The application will open in your default browser.")
    print("2. Enter a banking customer query and click Predict Intent.")
    print("3. To close the application, return to this terminal.")
    print("4. Press CTRL + C to stop Streamlit.")
    print("5. You will return to the Mini-SupportIQ main menu.")

    app_path = PROJECT_ROOT / "src" / "app.py"

    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app_path)
            ],
            cwd=PROJECT_ROOT
        )

    except KeyboardInterrupt:
        print("\nStreamlit application stopped by user.")

    except Exception as error:
        print("\nUnable to launch Streamlit application.")
        print("Error:", error)

    print("\nReturning to Mini-SupportIQ main menu...")


# Main menu
if __name__ == "__main__":

    while True:

        print("\n========================================")
        print("          MINI-SUPPORTIQ")
        print("========================================")

        print("1. Run Complete Data Preparation & Baseline Training")
        print("2. Customer Intent Prediction (DistilBERT)")
        print("3. Launch Streamlit Web Application")
        print("0. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":

            run_complete_pipeline()

        elif choice == "2":

            run_customer_prediction()

        elif choice == "3":

            launch_streamlit_app()

        elif choice == "0":

            print("\nExiting Mini-SupportIQ. Thank you!")
            break

        else:

            print("\nInvalid choice. Please select 0, 1, 2 or 3.")
