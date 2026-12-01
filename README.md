# Adverse Drug Reaction (ADR) Detection Pipeline

An end-to-end machine learning and web application system designed to detect and classify Adverse Drug Reactions (ADRs) from unstructured medical and patient text records.

---

## 📌 Overview
Adverse Drug Reactions are critical public health concerns. This project automates the extraction and classification of adverse event associations using natural language processing (NLP) and supervised classification models. The application is packaged with a Flask backend to provide real-time inference through a clean web interface.

---

## 🚀 Key Features
* **Text Preprocessing & NLP Pipeline:** Cleans, tokenizes, and vectorizes unstructured clinical text inputs using `TF-IDF Vectorization` (`tfidf_vectorizer.pkl`).
* **Supervised Machine Learning:** Evaluates and utilizes trained classification algorithms (`best_adr_model.pkl`) trained on labeled clinical adverse event datasets (`ade_classification.csv`).
* **Interactive Web Interface:** Lightweight frontend (`templates/landing.html`, `templates/index.html`) integrated with Flask endpoints for seamless user input and instant risk prediction.
* **Modular Pipeline Architecture:** Decoupled training and prediction workflows structured across `main.py` and `app.py`.

---

## 🛠️ Tech Stack & Tools
* **Language:** Python
* **Machine Learning & NLP:** Scikit-Learn, TF-IDF Vectorizer, Pickle
* **Web Framework & API:** Flask, REST endpoints
* **Frontend:** HTML5, CSS3, Jinja2 Templates
* **Data Processing:** Pandas, NumPy

---

## 📂 Project Structure
```text
ADR_Prediction_Project/
│
├── data/
│   └── ade_classification.csv     # Labeled adverse event dataset
├── templates/
│   ├── landing.html               # Welcome portal
│   └── index.html                 # Inference & input interface
├── app.py                         # Flask web server & inference routes
├── main.py                        # Model training & pipeline script
├── best_adr_model.pkl             # Serialized trained classifier
└── tfidf_vectorizer.pkl           # Fitted TF-IDF feature extractor
