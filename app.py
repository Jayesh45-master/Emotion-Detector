import streamlit as st
import pickle
import re
import numpy as np
import os
import nltk

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

# ----------------------------
# NLTK setup
# ----------------------------
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# ----------------------------
# Load AI model artifacts
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = load_model(os.path.join(BASE_DIR, "emotion_lstm_model.h5"))
tokenizer = pickle.load(open(os.path.join(BASE_DIR, "tokenizer.pkl"), "rb"))
label_encoder = pickle.load(open(os.path.join(BASE_DIR, "label_encoder.pkl"), "rb"))

# ----------------------------
# Preprocessing
# ----------------------------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
MAX_LEN = 50

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return tokens

# ----------------------------
# STEM-BASED KEYWORD ROOTS
# ----------------------------
EMOTION_STEMS = {
    "joy": [
        "happi", "joy", "excit", "glad", "delight", "pleas", "amaz"
    ],
    "sadness": [
        "sad", "loneli", "depress", "down", "hopeless", "unhappi", "cry"
    ],
    "anger": [
        "anger", "frustrat", "annoy", "furious", "irritat", "mad", "hate"
    ],
    "fear": [
        "scare", "afraid", "fear", "worr", "anxious", "terrifi", "panic"
    ],
    "love": [
        "love", "ador", "affect", "cherish", "care"
    ],
    "surprise": [
        "surpris", "shock", "unexpected", "amaz", "astonish", "wow"
    ]
}

def keyword_guided_emotion(tokens):
    stemmed_tokens = [stemmer.stem(t) for t in tokens]

    for emotion, roots in EMOTION_STEMS.items():
        for token in stemmed_tokens:
            if any(token.startswith(root) for root in roots):
                return emotion
    return None

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="AI Emotion Detector", page_icon="🧠")
st.title("🧠 AI-Based Emotion Detection System")
st.write("Neural model guided by linguistic intelligence (stem-aware).")

user_input = st.text_area("Enter a sentence")

RESPONSES = {
    "joy": "😊 Positive and uplifting emotion detected.",
    "sadness": "💙 Sad emotional tone detected.",
    "anger": "😠 Anger or frustration detected.",
    "fear": "😨 Fear or anxiety detected.",
    "love": "❤️ Affectionate emotion detected.",
    "surprise": "😲 Surprise detected."
}

if st.button("Detect Emotion"):
    if user_input.strip() == "":
        st.warning("Please enter text.")
    else:
        tokens = preprocess(user_input)
        clean_text = " ".join(tokens)

        # ----------------------------
        # AI prediction
        # ----------------------------
        seq = tokenizer.texts_to_sequences([clean_text])
        pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
        preds = model.predict(pad, verbose=0)[0]
        ai_emotion = label_encoder.inverse_transform([np.argmax(preds)])[0]

        # ----------------------------
        # Keyword-stem guidance
        # ----------------------------
        stem_emotion = keyword_guided_emotion(tokens)

        # ----------------------------
        # FINAL DECISION (single emotion)
        # ----------------------------
        final_emotion = stem_emotion if stem_emotion else ai_emotion

        st.subheader("Detected Emotion")
        st.success(final_emotion.upper())
        st.info(RESPONSES.get(final_emotion, "Emotion detected."))
