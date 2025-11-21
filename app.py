from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Load Flask
app = Flask(__name__)

# Load model
MODEL_PATH = "best_model.h5"
TOKENIZER_PATH = "tokenizer.pkl"
MAX_LEN = 200

model = load_model(MODEL_PATH)

# Load tokenizer
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

# Prediction function
def predict_review(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    prob = model.predict(padded, verbose=0)[0][0]
    label = "Positive 😀" if prob >= 0.5 else "Negative 😔"
    return label, round(float(prob), 3)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    prob = None
    review_text = ""

    if request.method == "POST":
        review_text = request.form["review"]
        result, prob = predict_review(review_text)

    return render_template("index.html", result=result, prob=prob, review=review_text)

if __name__ == "__main__":
    app.run(debug=True)
