prediction_history = []
from flask import Flask, render_template, request
import joblib
MODEL_ACCURACY = 84.78
ADR_RECALL = 83
MODEL_TYPE = "Logistic Regression (TF-IDF Based NLP)"
DATASET_SIZE = 23516
app = Flask(__name__)

# Load saved model and vectorizer
model = joblib.load("best_adr_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


def clean_text(text):
    import re
    import string
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

@app.route("/")
def landing():
    return render_template("landing.html")

@app.route("/analyze", methods=["GET", "POST"])
def home():

    prediction = None
    prob_adr = None
    prob_no_adr = None
    confidence = None
    important_words = []

    if request.method == "POST":
        user_input = request.form.get("text")

        if user_input:
            cleaned = clean_text(user_input)
            vectorized = vectorizer.transform([cleaned])

            pred = model.predict(vectorized)[0]
            probs = model.predict_proba(vectorized)[0]

            # probabilities
            prob_no_adr = round(probs[0] * 100, 2)
            prob_adr = round(probs[1] * 100, 2)

            # confidence
            if prob_adr >= 80:
                confidence = "High Confidence"
            elif prob_adr >= 60:
                confidence = "Medium Confidence"
            else:
                confidence = "Low Confidence"

            prediction = "ADR Detected" if pred == 1 else "No ADR Detected"

            # ---------- Explainability ----------
            feature_names = list(vectorizer.get_feature_names_out())
            coefficients = model.coef_[0]

            temp_words = []

            for word in cleaned.split():
                if word in feature_names:
                    index = feature_names.index(word)
                    weight = abs(float(coefficients[index]))
                    temp_words.append((word, weight))

            # sort words by importance
            temp_words = sorted(temp_words, key=lambda x: x[1], reverse=True)

            # keep top 5
            important_words = [w for w, _ in temp_words[:5]]

            # ---------- History ----------
            prediction_history.insert(0, {
                "text": user_input,
                "prediction": prediction,
                "prob_adr": prob_adr,
                "prob_no_adr": prob_no_adr
            })

            prediction_history[:] = prediction_history[:5]

    return render_template(
        "index.html",
        prediction=prediction,
        prob_adr=prob_adr,
        prob_no_adr=prob_no_adr,
        confidence=confidence,
        history=prediction_history,
        important_words=important_words
    )

    return render_template(
    "index.html",
    prediction=prediction,
    prob_adr=prob_adr,
    prob_no_adr=prob_no_adr,
    history=prediction_history,
    model_accuracy=MODEL_ACCURACY,
    adr_recall=ADR_RECALL,
    model_type=MODEL_TYPE,
    dataset_size=DATASET_SIZE,
    confidence=confidence
)
    


from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4
from flask import send_file
import io
from datetime import datetime


@app.route("/download_report")
def download_report():
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    elements = []

    styles = getSampleStyleSheet()

    # Title
    elements.append(Paragraph("<b>ADR Prediction Clinical Report</b>", styles["Title"]))
    elements.append(Spacer(1, 0.3 * inch))

    if prediction_history:
        latest = prediction_history[0]

        # Timestamp
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elements.append(Paragraph(f"<b>Generated On:</b> {now}", styles["Normal"]))
        elements.append(Spacer(1, 0.2 * inch))

        # Clinical Text
        elements.append(Paragraph("<b>Clinical Text:</b>", styles["Heading3"]))
        elements.append(Spacer(1, 0.1 * inch))
        elements.append(Paragraph(latest["text"], styles["Normal"]))
        elements.append(Spacer(1, 0.3 * inch))

        # 🔥 Prepare colored prediction BEFORE creating table
        prediction_text = latest["prediction"]

        if "ADR Detected" in prediction_text:
            prediction_text = f"<font color='red'>{prediction_text}</font>"
        else:
            prediction_text = f"<font color='green'>{prediction_text}</font>"

        # Table Data
        data = [
            ["Prediction", prediction_text],
            ["ADR Risk (%)", f"{latest['prob_adr']}%"],
            ["No ADR Probability (%)", f"{latest['prob_no_adr']}%"],
            ["Model Used", "Logistic Regression (TF-IDF NLP)"],
            ["Dataset Size", "23,516 clinical records"]
        ]

        table = Table(data, colWidths=[2.5 * inch, 3 * inch])
        table.setStyle(TableStyle([
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))

        elements.append(table)

    doc.build(elements)
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="ADR_Clinical_Report.pdf",
        mimetype="application/pdf"
    )

if __name__ == "__main__":
    app.run(debug=True)