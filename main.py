# ==========================================================
# 1️⃣ IMPORT LIBRARIES
# ==========================================================

import pandas as pd
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score


# ==========================================================
# 2️⃣ LOAD DATA
# ==========================================================

df = pd.read_csv("data/ade_classification.csv")

print("Dataset Loaded Successfully")
print("Shape:", df.shape)


# ==========================================================
# 3️⃣ TEXT CLEANING
# ==========================================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

df['clean_text'] = df['text'].apply(clean_text)

print("\nText Cleaning Done")


# ==========================================================
# 4️⃣ TEXT VECTORIZATION (TF-IDF)
# ==========================================================

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

print("\nText Vectorization Done")
print("Feature Matrix Shape:", X.shape)


# ==========================================================
# 5️⃣ TRAIN-TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTrain-Test Split Done")
print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ==========================================================
# 6️⃣ MODEL TRAINING (Logistic Regression)
# ==========================================================

model = LogisticRegression(max_iter=1000, class_weight='balanced')

model.fit(X_train, y_train)

print("\nModel Training Completed")
# ==========================================================
# 6️⃣ MODEL TRAINING & COMPARISON
# ==========================================================

from sklearn.ensemble import RandomForestClassifier

# ----- Logistic Regression -----
print("\nTraining Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')
lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

print("\nLogistic Regression Results:")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print(classification_report(y_test, lr_pred))


# ----- Random Forest -----
print("\nTraining Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Results:")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))


# ==========================================================
# 7️⃣ MODEL EVALUATION
# ==========================================================

y_pred = model.predict(X_test)

print("\nModel Evaluation Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# ==========================================================
# 7️⃣ MODEL EVALUATION
# ==========================================================

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

y_pred = model.predict(X_test)

print("\nModel Evaluation Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==========================================================
# 8️⃣ SAVE BEST MODEL AND VECTORIZER
# ==========================================================

import joblib

# Choose your best model
best_model = lr_model   # change to rf_model if RF is better

joblib.dump(best_model, "best_adr_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel and Vectorizer Saved Successfully!")

# ==========================================================
# 8️⃣ SAVE BEST MODEL AND VECTORIZER
# ==========================================================

import joblib

print("\nSaving Best Model...")

best_model = lr_model  # Logistic Regression is better for ADR recall

joblib.dump(best_model, "best_adr_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model and Vectorizer Saved Successfully!")