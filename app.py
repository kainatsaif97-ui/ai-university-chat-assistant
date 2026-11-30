import json
import os
import pickle
import random
import re

from flask import Flask, jsonify, render_template, request
import nltk
from nltk.stem import WordNetLemmatizer
import numpy as np
from tensorflow.keras.models import load_model

try:
    from flask_mysqldb import MySQL
except ImportError:
    MySQL = None

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Optional MySQL configuration (safe fallback if offline)
app.config["MYSQL_HOST"] = os.environ.get("MYSQL_HOST", "localhost")
app.config["MYSQL_USER"] = os.environ.get("MYSQL_USER", "root")
app.config["MYSQL_PASSWORD"] = os.environ.get("MYSQL_PASSWORD", "")
app.config["MYSQL_DB"] = os.environ.get("MYSQL_DB", "university_bot")

mysql = MySQL(app) if MySQL else None


def ensure_nltk_data():
    for pkg, path in [
        ("punkt", "tokenizers/punkt"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass


ensure_nltk_data()
lemmatizer = WordNetLemmatizer()


def load_artifacts():
    with open(os.path.join(BASE_DIR, "intent.json"), "r", encoding="utf-8") as f:
        intents_data = json.load(f)
    with open(os.path.join(BASE_DIR, "words.pkl"), "rb") as f:
        words_data = pickle.load(f)
    with open(os.path.join(BASE_DIR, "classes.pkl"), "rb") as f:
        classes_data = pickle.load(f)
    keras_model = load_model(os.path.join(BASE_DIR, "chatbot_model.h5"))
    return intents_data, words_data, classes_data, keras_model


intents, words, classes, model = load_artifacts()


def tokenize_sentence(sentence):
    try:
        tokens = nltk.word_tokenize(sentence)
    except LookupError:
        tokens = re.findall(r"\b\w+\b", sentence.lower())
    return [lemmatizer.lemmatize(w.lower()) for w in tokens]


def bag_of_words(sentence, vocab):
    sentence_words = tokenize_sentence(sentence)
    bag = [0] * len(vocab)
    for sw in sentence_words:
        for i, word in enumerate(vocab):
            if word == sw:
                bag[i] = 1
    return np.array(bag, dtype=np.float32)


def predict_intent(sentence, threshold=0.25):
    bow = bag_of_words(sentence, words)
    probs = model.predict(np.array([bow]), verbose=0)[0]
    results = [[i, p] for i, p in enumerate(probs) if p > threshold]
    results.sort(key=lambda x: x[1], reverse=True)
    return [{"intent": classes[r[0]], "probability": float(r[1])} for r in results]


def get_bot_reply(user_message):
    predicted = predict_intent(user_message)
    if not predicted:
        return "fallback", "Please contact university administration for the latest details."

    top_tag = predicted[0]["intent"]
    for intent in intents.get("intents", []):
        if intent.get("tag") == top_tag:
            responses = intent.get("responses", [])
            if responses:
                return top_tag, random.choice(responses)

    return top_tag, "Please contact university administration for the latest details."


def log_chat_to_db(tag, user_msg, bot_res):
    if mysql is None:
        return
    try:
        cur = mysql.connection.cursor()
        cur.execute(
            "INSERT INTO chat_logs (tag, user_msg, bot_res) VALUES (%s, %s, %s)",
            (tag, user_msg, bot_res),
        )
        mysql.connection.commit()
        cur.close()
    except Exception:
        pass


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/get_response", methods=["POST"])
def get_response():
    data = request.get_json(silent=True) or {}
    user_message = str(data.get("message") or data.get("msg") or "").strip()

    if not user_message:
        return jsonify({"reply": "Please type a question first."}), 400

    tag, reply = get_bot_reply(user_message)
    log_chat_to_db(tag, user_message, reply)
    return jsonify({"reply": reply, "tag": tag})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)