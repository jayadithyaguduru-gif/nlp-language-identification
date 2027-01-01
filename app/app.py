
import streamlit as st
import joblib
import unicodedata
import os

# Page configuration
st.set_page_config(
    page_title="Language Identification System",
    page_icon="🌍",
    layout="centered"
)

# Load saved model
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "language_identification_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model_data = load_model()

vectorizer = model_data["vectorizer"]
svm_model = model_data["svm_model"]
language_names = model_data["language_names"]

# Text preprocessing
def preprocess_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.strip()
    return text

# Application interface
st.title("🌍 Automatic Language Identification")
st.write(
    "Identify the written language using "
    "Character N-Grams and Machine Learning."
)

st.info("Supported languages: English, Hindi, Gujarati, Marathi, Bengali, Tamil, Telugu and Urdu.")

# User input
user_text = st.text_area(
    "Enter your paragraph here:",
    height=180,
    placeholder="Type or paste your text..."
)

# Prediction button
if st.button("Predict Language", type="primary"):

    if user_text.strip():

        cleaned_text = preprocess_text(user_text)

        text_features = vectorizer.transform([cleaned_text])

        prediction = svm_model.predict(text_features)[0]

        language = language_names[prediction]

        st.success("Language Identified Successfully!")

        st.subheader("Predicted Language:")
        st.header(language)

        st.write("Language Code:", prediction)

    else:
        st.warning("Please enter some text first.")

st.divider()

st.caption(
    "NLP Project | Character N-Grams + TF-IDF + Linear SVM"
)
