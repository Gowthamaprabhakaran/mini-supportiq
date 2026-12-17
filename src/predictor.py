
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "mini_supportiq_improved_model"

# Prediction configuration
CONFIDENCE_THRESHOLD = 70.0
MAX_LENGTH = 64

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load trained DistilBERT model
def load_distilbert_model():

    print("Loading DistilBERT model...")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH)
    )

    model.to(DEVICE)
    model.eval()

    mapping_path = MODEL_PATH / "intent_mapping.json"

    with open(mapping_path, "r", encoding="utf-8") as file:
        intent_mapping = json.load(file)

    print("DistilBERT model loaded successfully!")

    return tokenizer, model, intent_mapping


# Predict customer query
def predict_customer_query(query, tokenizer, model, intent_mapping):

    if not query or not query.strip():
        raise ValueError("Please enter a valid customer query.")

    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]

    confidence, predicted_index = torch.max(probabilities, dim=0)

    predicted_index = predicted_index.item()
    confidence_score = confidence.item() * 100

    predicted_intent = intent_mapping[str(predicted_index)]

    status = (
        "High confidence"
        if confidence_score >= CONFIDENCE_THRESHOLD
        else "Needs review"
    )

    return {
        "query": query,
        "predicted_intent": predicted_intent,
        "confidence": round(confidence_score, 2),
        "status": status
    }


# Get top 3 predictions
def get_top_predictions(query, tokenizer, model, intent_mapping):

    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]

    top_probabilities, top_indices = torch.topk(probabilities, 3)

    predictions = []

    for probability, index in zip(top_probabilities, top_indices):

        index = index.item()

        predictions.append({
            "intent": intent_mapping[str(index)],
            "confidence": round(probability.item() * 100, 2)
        })

    return predictions


# Direct execution
if __name__ == "__main__":

    tokenizer, model, intent_mapping = load_distilbert_model()

    query = "My virtual card is not working"

    result = predict_customer_query(
        query, tokenizer, model, intent_mapping
    )

    print("\nPrediction Result:")
    print(result)

    print("\nTop 3 Predictions:")

    top_predictions = get_top_predictions(
        query, tokenizer, model, intent_mapping
    )

    for prediction in top_predictions:
        print(prediction)
