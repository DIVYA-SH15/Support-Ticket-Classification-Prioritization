import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords first time only
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("support_tickets.csv")

# Text Cleaning
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)

    words = [
        word for word in text.split()
        if word not in stop_words
    ]

    return " ".join(words)

df["Cleaned"] = df["Ticket"].apply(clean_text)

# -----------------------------
# CATEGORY CLASSIFICATION
# -----------------------------

X = df["Cleaned"]
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

category_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", RandomForestClassifier(random_state=42))
])

category_model.fit(X_train, y_train)

category_predictions = category_model.predict(X_test)

print("\nCATEGORY CLASSIFICATION")
print("-" * 30)
print("Accuracy:",
      accuracy_score(y_test, category_predictions))

print(classification_report(
    y_test,
    category_predictions
))

# -----------------------------
# PRIORITY CLASSIFICATION
# -----------------------------

y_priority = df["Priority"]

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X,
    y_priority,
    test_size=0.2,
    random_state=42
)

priority_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", RandomForestClassifier(random_state=42))
])

priority_model.fit(X_train2, y_train2)

priority_predictions = priority_model.predict(X_test2)

print("\nPRIORITY CLASSIFICATION")
print("-" * 30)
print("Accuracy:",
      accuracy_score(y_test2, priority_predictions))

print(classification_report(
    y_test2,
    priority_predictions
))

# -----------------------------
# TEST NEW TICKET
# -----------------------------

new_ticket = [
    "My payment was deducted twice"
]

predicted_category = category_model.predict(new_ticket)

predicted_priority = priority_model.predict(new_ticket)

print("\nNEW TICKET ANALYSIS")
print("-" * 30)
print("Ticket:", new_ticket[0])
print("Category:", predicted_category[0])
print("Priority:", predicted_priority[0])