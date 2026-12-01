import pickle
import re
import string
from pathlib import Path

import nltk
import numpy as np
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

st.set_page_config(page_title="SpamShield AI", page_icon="🛡️")


# ---------- NLTK ----------
@st.cache_resource
def setup_nltk():
    for resource in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(resource, quiet=True)


setup_nltk()
ps = PorterStemmer()


# ---------- Text preprocessing (must match the notebook) ----------
def transform_text(text):
    text = text.lower()
    text = re.sub(r"(https?\S+|www\.\S+|\b[\w-]+\.(?:com|ly|in|co|net|org)\S*)", " urltoken ", text)
    text = re.sub(r"\b\d{10,}\b", " phonetoken ", text)
    text = re.sub(r"[£$€₹]\s?\d[\d,\.]*|\brs\.?\s?\d[\d,\.]*", " moneytoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    text = text.replace("!", " exclamtoken ")
    words = nltk.word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    words = [w for w in words if w not in stop_words and w not in string.punctuation and w.isalnum()]
    return " ".join(ps.stem(w) for w in words)


# ---------- Load the model saved by the notebook ----------
@st.cache_resource
def load_model():
    path = Path(__file__).resolve().parent / "spam_pipeline.pkl"
    if not path.exists():
        st.error("spam_pipeline.pkl not found. Run the notebook first and keep the file next to app.py.")
        st.stop()
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"Could not load the model: {e}")
        st.info("Use the same scikit-learn version that was used to train it.")
        st.stop()


model = load_model()


def get_spam_score(message):
    """Spam score between 0 and 1 (same as predict_spam in the notebook)."""
    text = [transform_text(message)]
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(text)[0][1])
    return float(1 / (1 + np.exp(-model.decision_function(text)[0])))  # LinearSVC


# ---------- Page ----------
st.title("🛡️ SpamShield AI")
st.caption("Paste a message or email to check if it is spam.")

message = st.text_area("Message", height=150, placeholder="Paste your message here...")

with st.expander("Settings"):
    threshold = st.slider(
        "Spam threshold", 0.10, 0.90, 0.50, 0.05,
        help="Lower catches more spam (more false alarms). Higher gives fewer false alarms.",
    )

if st.button("Check message", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        score = get_spam_score(message)
        if score >= threshold:
            st.error("🚨 Spam. Do not click links or share personal details.")
        else:
            st.success("✅ Not spam.")
        st.progress(min(max(int(score * 100), 0), 100))
        st.write(f"Spam score: **{score * 100:.1f}%**")