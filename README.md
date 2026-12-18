# Mini-SupportIQ – Banking Customer Intent Classification

## 1. Project Overview

Mini-SupportIQ is a machine learning-based banking customer support application that identifies customer intents from text-based banking enquiries.

The project uses Natural Language Processing (NLP) techniques to classify customer queries into 77 banking-related intent categories using the BANKING77 dataset.

It implements a TF-IDF with Logistic Regression baseline model and an improved fine-tuned DistilBERT model. The application provides predicted intent, confidence score, prediction status and top 3 possible intents.

## 2. 🚀 Live Demo

**Try Mini-SupportIQ:** [Launch Live Application](https://mini-supportiq.streamlit.app/)

Mini-SupportIQ is publicly deployed using Streamlit Community Cloud. Users can enter banking-related customer queries and view:

- Predicted customer intent
- Prediction confidence score
- Top 3 predicted intents

**Source Code:** [GitHub Repository](https://github.com/Gowthamaprabhakaran/mini-supportiq)

## 3. Key Features

- Classifies banking customer enquiries into 77 intent categories.
- Implements TF-IDF and Logistic Regression as a baseline model.
- Uses an improved fine-tuned DistilBERT model for intent classification.
- Displays prediction confidence scores.
- Provides confidence-based prediction status.
- Displays the top 3 predicted intents.
- Supports terminal-based customer query prediction.
- Provides an interactive Streamlit web application.
- Includes data preparation, model training and evaluation workflows.

## 4. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| NLP Model | DistilBERT |
| Deep Learning | PyTorch |
| Machine Learning | Scikit-learn |
| Text Vectorization | TF-IDF |
| Baseline Algorithm | Logistic Regression |
| NLP Framework | Hugging Face Transformers |
| Dataset | BANKING77 |
| Data Processing | Pandas, NumPy |
| Model Serialization | Joblib |
| Web Application | Streamlit |

## 5. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/Gowthamaprabhakaran/mini-supportiq.git
cd mini-supportiq
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

## 6. How to Run the Project

Run the main application from the project root directory:

```bash
python mini_supportiq.py
```

The application provides the following menu:

| Option | Functionality |
|---|---|
| 1 | Run Complete Data Preparation and Baseline Training |
| 2 | Customer Intent Prediction using DistilBERT |
| 3 | Launch Streamlit Web Application |
| 0 | Exit |

### Option 1: Data Preparation and Baseline Training

- Loads the BANKING77 dataset.
- Cleans and prepares the data.
- Splits the training data into training and validation datasets.
- Trains the TF-IDF and Logistic Regression model.
- Evaluates model performance.
- Saves the trained baseline model and evaluation results.

### Option 2: Terminal-Based Prediction

- Loads the pre-trained improved DistilBERT model.
- Accepts customer queries through the terminal.
- Displays the predicted intent, confidence score and prediction status.
- Displays the top 3 predictions.

Enter `exit` to return to the main menu.

### Option 3: Streamlit Web Application

Launches the Mini-SupportIQ web interface.

- Enter a banking-related customer query.
- Click the Predict Intent button.
- View the predicted intent and confidence score.
- Check the prediction status and top 3 predictions.

The improved DistilBERT model is already included in the project, so it does not need to be retrained to run predictions.

## 7. Dataset Description

**Dataset:** BANKING77

BANKING77 is a banking customer support dataset containing text-based customer enquiries classified into 77 intent categories.

### Dataset Distribution

| Dataset | Records |
|---|---:|
| Training | 8,502 |
| Validation | 1,501 |
| Testing | 3,080 |
| Total | 13,083 |

The original training dataset is divided into training and validation datasets using an 85:15 split.

The test dataset is used for final model evaluation.

## 8. Project Architecture

The project follows a modular Python architecture.

### Workflow

1. **Data Preparation:** Loads, cleans, splits and saves the BANKING77 dataset.
2. **Baseline Model:** Applies TF-IDF vectorization and Logistic Regression for intent classification.
3. **Improved Model:** Uses a fine-tuned DistilBERT model for improved intent classification.
4. **Prediction:** Processes customer queries and generates intent predictions with confidence scores.
5. **User Interface:** Provides terminal-based prediction and a Streamlit web application.

## 9. Project Folder Structure

```text
mini-supportiq/
│
├── .streamlit/
├── .venv/
├── data/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
│
├── Mini_SupportIQ_Improved_Model/
│   ├── config.json
│   ├── intent_mapping.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
│
├── models/
│   └── logistic_model.joblib
│
├── outputs/
│   └── baseline_results.json
│
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── data_pipeline.py
│   ├── model.py
│   ├── predictor.py
│   └── train.py
│
├── tests/
├── mini_supportiq.py
├── requirements.txt
├── .gitignore
└── README.md
```

### Module Description

| File | Responsibility |
|---|---|
| mini_supportiq.py | Main application controller |
| data_pipeline.py | Dataset loading, cleaning and preparation |
| model.py | Baseline model creation and saving |
| train.py | Baseline model training and evaluation |
| predictor.py | DistilBERT model loading and prediction |
| app.py | Streamlit web application |
| requirements.txt | Project dependencies |
| .gitignore | Excludes unnecessary files from Git |

## 10. Model Performance

The project implements three model configurations.

### Logistic Regression – Baseline

| Metric | Test Result |
|---|---:|
| Accuracy | 81.27% |
| Macro Precision | 82.97% |
| Macro Recall | 81.27% |
| Macro F1-score | 81.13% |

### Original DistilBERT

| Metric | Test Result |
|---|---:|
| Accuracy | 85.49% |
| Weighted F1-score | 84.78% |

### Improved DistilBERT

| Metric | Test Result |
|---|---:|
| Accuracy | 91.23% |
| Weighted Precision | 91.80% |
| Weighted Recall | 91.23% |
| Weighted F1-score | 91.25% |

The improved DistilBERT model achieved 91.23% test accuracy.

*Note: The baseline metrics use macro averaging, whereas the DistilBERT metrics use weighted averaging. These averaging methods are different and should be considered when comparing model performance.*

## 11. Sample Prediction

**Customer Query:**

```text
My virtual card is not working
```

**Prediction Result:**

| Output | Result |
|---|---|
| Predicted Intent | virtual_card_not_working |
| Confidence Score | 85.85% |
| Prediction Status | High confidence |

**Top 3 Predictions:**

| Rank | Intent | Confidence |
|---|---|---:|
| 1 | virtual_card_not_working | 85.85% |
| 2 | getting_virtual_card | 4.91% |
| 3 | disposable_card_limits | 1.13% |

The application uses a 70% confidence threshold as a heuristic to label predictions as High confidence or Needs review.

## 12. Future Enhancements

- Expand the application to support additional banking intent categories.
- Improve confidence-based prediction and manual review workflows.
- Explore further model optimisation.
- Enhance the user interface and prediction reporting.
- Integrate the application with external customer support systems.

## 13. Project Summary

Mini-SupportIQ demonstrates an end-to-end NLP-based banking customer intent classification workflow, covering dataset preparation, baseline machine learning, transformer-based model improvement, evaluation and application development.

It combines traditional machine learning and deep learning approaches to build an interactive banking customer support intent classification application.
