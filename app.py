# import streamlit as st
# import pickle
# import string

# import nltk
# from nltk.corpus import stopwords
# from nltk.stem.porter import PorterStemmer  

# ps = PorterStemmer()

# def transform_text(text):
#     text = text.lower()
#     text = nltk.word_tokenize(text)

#     y = []
#     for i in text:
#         if i.isalnum():
#             y.append(i)

#     text = y[:]
#     y.clear()

#     for i in text :
#         if i not in stopwords.words('english') and i not in string.punctuation:
#             y.append(i)

#     text = y[:]
#     y.clear()

#     for i in text:
#         y.append(ps.stem(i))

#     return " ".join(y)

# tfidf = pickle.load(open('vectorizer.pkl','rb'))
# model = pickle.load(open('model.pkl','rb'))

# # tfidf = pickle.load(open(r'archive\vectorizer.pkl','rb'))  # rb = read binary mode
# # model = pickle.load(open(r'archive\model.pkl', 'rb'))

# st.title("Email/SMS Spam Classifer : ")
# input_sms = st.text_input("Enter the massage ")

# if st.button("Predict"):
#     # 1. preprocess
#     transform_sms = transform_text(input_sms)
#     # 2. vectorize
#     vector_input = tfidf.transform([transform_sms])
#     # 3. predict 
#     result = model.predict(vector_input)[0]
#     # 4. display
#     if result == 1:
#         st.header("Spam")
#     else:
#         st.header("Not Spam")







import streamlit as st
import pickle
import os
import string
import nltk
import numpy as np

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SpamShield AI",
    page_icon="🛡️",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #38bdf8;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #cbd5e1;
}

.result-box {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 25px;
    font-weight: bold;
}

.spam {
    background-color: #7f1d1d;
    color: #fecaca;
}

.not-spam {
    background-color: #14532d;
    color: #bbf7d0;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# NLTK SETUP
# ==========================================

@st.cache_resource
def setup_nltk():

    try:

        nltk.download(
            "punkt",
            quiet=True
        )

        nltk.download(
            "punkt_tab",
            quiet=True
        )

        nltk.download(
            "stopwords",
            quiet=True
        )

        return True

    except Exception as e:

        st.error(f"NLTK setup error: {e}")

        return False


setup_nltk()


# ==========================================
# TEXT PREPROCESSING
# ==========================================

ps = PorterStemmer()


def transform_text(text):

    text = text.lower()

    # Tokenization
    words = nltk.word_tokenize(text)

    # Keep alphanumeric words
    words = [
        word for word in words
        if word.isalnum()
    ]

    # Remove stopwords and punctuation
    stop_words = set(stopwords.words("english"))

    words = [
        word for word in words
        if word not in stop_words
        and word not in string.punctuation
    ]

    # Stemming
    words = [
        ps.stem(word)
        for word in words
    ]

    # Join words
    return " ".join(words)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    try:

        # Load TF-IDF Vectorizer
        with open("vectorizer.pkl", "rb") as file:

            tfidf = pickle.load(file)

        # Load Classification Model
        with open("model.pkl", "rb") as file:

            model = pickle.load(file)

        return tfidf, model

    except ModuleNotFoundError as e:

        st.error(
            f"Missing Python module: {e.name}"
        )

        st.info(
            "Your saved model may require a different "
            "NumPy or scikit-learn version."
        )

        st.stop()

    except FileNotFoundError as e:

        st.error(
            f"Model file not found: {e.filename}"
        )

        st.info(
            "Make sure vectorizer.pkl and model.pkl "
            "are present in your project folder."
        )

        st.stop()

    except Exception as e:

        st.error(
            f"Unable to load saved model: {e}"
        )

        st.stop()


# ==========================================
# LOAD SAVED FILES
# ==========================================

tfidf, model = load_model()


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🛡️ SpamShield AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent SMS Spam Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.divider()


# ==========================================
# INPUT SECTION
# ==========================================

st.subheader("📩 Analyze Your SMS")

sms = st.text_area(
    "Enter your SMS message below:",
    placeholder="Example: Congratulations! You have won a free prize...",
    height=180
)


# ==========================================
# BUTTONS
# ==========================================

col1, col2 = st.columns(2)

with col1:

    analyze_button = st.button(
        "🔍 Analyze Message",
        use_container_width=True
    )

with col2:

    clear_button = st.button(
        "🗑️ Clear Message",
        use_container_width=True
    )


# ==========================================
# CLEAR BUTTON
# ==========================================

if clear_button:

    st.rerun()


# ==========================================
# PREDICTION
# ==========================================

if analyze_button:

    if not sms.strip():

        st.warning(
            "Please enter an SMS message first."
        )

    else:

        try:

            with st.spinner(
                "Analyzing your message..."
            ):

                # Text preprocessing
                transformed_sms = transform_text(sms)

                # Convert text into numerical features
                vector_input = tfidf.transform(
                    [transformed_sms]
                )

                # Prediction
                prediction = model.predict(
                    vector_input
                )[0]

                # Confidence
                confidence = None

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(
                        vector_input
                    )[0]

                    confidence = float(
                        np.max(probabilities)
                    ) * 100

            st.divider()

            st.subheader("📊 Prediction Result")

            # Spam
            if prediction == 1:

                st.markdown(
                    """
                    <div class="result-box spam">
                    🚨 SPAM MESSAGE
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.warning(
                    "This message appears to be spam. "
                    "Be careful before clicking links "
                    "or sharing personal information."
                )

            # Not Spam
            else:

                st.markdown(
                    """
                    <div class="result-box not-spam">
                    ✅ NOT SPAM
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.success(
                    "This message appears to be legitimate "
                    "according to the model."
                )

            # Confidence Score
            if confidence is not None:

                st.write("")

                st.subheader("🎯 Prediction Confidence")

                st.progress(
                    int(confidence)
                )

                st.write(
                    f"Confidence: {confidence:.2f}%"
                )

            # Original Message
            st.divider()

            st.subheader("📝 Analyzed Message")

            st.write(sms)

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8;">
        SpamShield AI | Machine Learning SMS Classifier
    </div>
    """,
    unsafe_allow_html=True
)
