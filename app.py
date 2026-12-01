import re
import pickle
import numpy as np
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ---------- Setup ----------
st.set_page_config(page_title="SMS Spam Detector", page_icon="✉️")

for pkg in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(pkg, quiet=True)

ps = PorterStemmer()
STOP = set(stopwords.words("english"))

URL_RE = re.compile(r"(https?\S+|www\.\S+|\b[\w-]+\.(?:com|ly|in|co|net|org)\S*)")
PHONE_RE = re.compile(r"\b\d{10,}\b")
MONEY_RE = re.compile(r"[£$€₹]\s?\d[\d,\.]*|\brs\.?\s?\d[\d,\.]*")
NUM_RE = re.compile(r"\d+")


# Must be identical to the notebook's preprocessing
def transform_text(text):
    text = text.lower()
    text = URL_RE.sub(" urltoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    text = MONEY_RE.sub(" moneytoken ", text)
    text = NUM_RE.sub(" numtoken ", text)
    text = text.replace("!", " exclamtoken ")
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t.isalnum() and t not in STOP]
    return " ".join(ps.stem(t) for t in tokens)


@st.cache_resource
def load_model():
    with open("spam_pipeline.pkl", "rb") as f:
        return pickle.load(f)


def predict_spam(pipe, message, threshold):
    text = transform_text(message)
    if hasattr(pipe, "predict_proba"):
        score = float(pipe.predict_proba([text])[0][1])
    else:  # LinearSVC has no probabilities
        score = float(1 / (1 + np.exp(-pipe.decision_function([text])[0])))
    return score >= threshold, score


# ---------- UI ----------
st.title("✉️ SMS Spam Detector")
st.write("Paste a message below and check whether it looks like spam.")

try:
    pipe = load_model()
except FileNotFoundError:
    st.error("`spam_pipeline.pkl` not found. Run the notebook first and keep the file next to `app.py`.")
    st.stop()

threshold = st.sidebar.slider(
    "Spam threshold", 0.1, 0.9, 0.5, 0.05,
    help="Raise for fewer false alarms, lower to catch more spam.",
)

message = st.text_area("Message", height=150, placeholder="Type or paste an SMS / email here...")

if st.button("Check message", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        is_spam, score = predict_spam(pipe, message, threshold)
        if is_spam:
            st.error("🚨 This looks like **SPAM**")
        else:
            st.success("✅ This looks like **NOT SPAM**")
        st.progress(min(max(score, 0.0), 1.0), text=f"Spam score: {score:.2f}")