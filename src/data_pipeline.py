
import os
import pandas as pd

from datasets import load_dataset
from sklearn.model_selection import train_test_split


# 1. Create data directory
def create_data_directory():
    os.makedirs("data", exist_ok=True)


# 2. Load BANKING77 dataset
def load_dataset_data():

    print("Loading BANKING77 dataset...")

    dataset = load_dataset("PolyAI/banking77")

    train_df = dataset["train"].to_pandas()
    test_df = dataset["test"].to_pandas()

    label_names = dataset["train"].features["label"].names

    train_df["intent"] = train_df["label"].map(
        lambda x: label_names[x]
    )

    test_df["intent"] = test_df["label"].map(
        lambda x: label_names[x]
    )

    return train_df, test_df


# 3. Clean dataset
def clean_data(df):

    df = df.copy()

    df = df.dropna(subset=["text", "label", "intent"])

    df["text"] = df["text"].astype(str).str.strip()

    df = df[df["text"] != ""]

    return df


# 4. Split training dataset
def split_dataset(train_df):

    train_data, val_data = train_test_split(
        train_df,
        test_size=0.15,
        random_state=42,
        stratify=train_df["label"]
    )

    return train_data, val_data


# 5. Save prepared datasets
def save_dataset(train_data, val_data, test_data):

    train_data.to_csv("data/train.csv", index=False)
    val_data.to_csv("data/validation.csv", index=False)
    test_data.to_csv("data/test.csv", index=False)

    print("\nPrepared datasets saved successfully!")


# 6. Display dataset information
def display_dataset_info(train_data, val_data, test_data):

    print("\n========== DATASET INFORMATION ==========")

    print("Training records:", len(train_data))
    print("Validation records:", len(val_data))
    print("Testing records:", len(test_data))

    print("Unique intents:", train_data["intent"].nunique())


# 7. Standalone execution
if __name__ == "__main__":

    create_data_directory()

    train_df, test_df = load_dataset_data()

    print("\nOriginal training records:", len(train_df))
    print("Original testing records:", len(test_df))

    train_df = clean_data(train_df)
    test_df = clean_data(test_df)

    print("\nDuplicate training enquiries:",
          train_df["text"].duplicated().sum())

    print("Duplicate testing enquiries:",
          test_df["text"].duplicated().sum())

    train_data, val_data = split_dataset(train_df)

    save_dataset(train_data, val_data, test_df)

    display_dataset_info(train_data, val_data, test_df)

    print("\nDataset preparation completed successfully!")
