import pandas as pd
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_data(csv_path):
    df = pd.read_csv(csv_path)

    # Keep only required columns
    df = df[["Text", "Label"]]

    # Drop missing values
    df = df.dropna(subset=["Text", "Label"])

    # Clean text
    df["Text"] = df["Text"].astype(str).apply(clean_text)

    # Convert labels to binary
    def map_label(label):
        label = label.lower()
        if label in ["bullying", "sexual", "ethnicity"]:
            return 1
        elif label in ["not-bullying", "other"]:
            return 0
        else:
            return None

    df["CB_Label"] = df["Label"].apply(map_label)

    # Remove unknown labels
    df = df.dropna(subset=["CB_Label"])
    df["CB_Label"] = df["CB_Label"].astype(int)

    return df
