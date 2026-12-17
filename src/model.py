
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = PROJECT_ROOT / "models"

DEFAULT_MODEL_PATH = MODEL_DIRECTORY / "logistic_model.joblib"


# 1. Build TF-IDF + Logistic Regression model
def build_model():

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                max_features=20000
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    return model


# 2. Save trained model
def save_model(model, path=DEFAULT_MODEL_PATH):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)

    print("Baseline model saved:", path)


# 3. Load trained model
def load_model(path=DEFAULT_MODEL_PATH):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}"
        )

    return joblib.load(path)


# 4. Standalone execution
if __name__ == "__main__":

    print("Building Logistic Regression model...")

    model = build_model()

    print("Model pipeline created successfully!")
    print(model)