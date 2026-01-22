import os
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Make src importable
sys.path.append(os.path.abspath("src"))

from preprocess import preprocess_data

# -------------------- Load Data --------------------
df = preprocess_data("data/raw/Cyberbullying and Harassment Detection Using Advanced Machine Learning.csv")

X = df["Text"]
y = df["CB_Label"]

# -------------------- Train-Test Split --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------- Model Pipeline --------------------
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000,
        min_df=5
    )),
    ("clf", LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ))
])

# -------------------- Train --------------------
model.fit(X_train, y_train)

# -------------------- Evaluate --------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -------------------- Save Model --------------------
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/bully_model.pkl")

print("\n✅ Model trained and saved to model/bully_model.pkl")
