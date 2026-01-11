# Emotion AI Project

An AI-based emotion detection system that combines a trained deep learning model
(LSTM) with stem-aware linguistic guidance to deliver accurate, consistent, and
explainable emotion predictions.

This project focuses on **real-world correctness**, not just raw model accuracy.
When language is clear, the system responds clearly. When language is nuanced,
the AI model handles interpretation intelligently.

---

## Why This Project Exists

Pure deep learning emotion classifiers often struggle with:
- Emotion overlap (joy vs love)
- Different word forms (frustrated, frustrating, frustration)
- Dataset imbalance causing biased predictions

This project solves these issues using a **hybrid AI approach**:
- A neural network learns emotional patterns from data
- Linguistic rules guide the model for clarity and robustness

The result is an AI system that is:
- Reliable
- Explainable
- Predictable
- Demo-ready

---

## Key Features

- LSTM-based emotion classification
- Stem-aware keyword guidance
- Single clear emotion output (no mixed emotions)
- Streamlit interactive demo
- Supported emotions:
  - Joy
  - Sadness
  - Anger
  - Fear
  - Love
  - Surprise

---

## How the System Works

1. User enters a sentence
2. Text is cleaned, tokenized, and normalized
3. The LSTM model predicts emotional context
4. A stem-aware keyword engine checks for strong emotional cues
5. Final emotion is selected using guided AI inference
6. One clear emotion is returned to the user

This design mirrors how real production NLP systems are built.

---

## Project Structure

# Emotion AI Project

An AI-based emotion detection system that combines a trained deep learning model
(LSTM) with stem-aware linguistic guidance to deliver accurate, consistent, and
explainable emotion predictions.

This project focuses on **real-world correctness**, not just raw model accuracy.
When language is clear, the system responds clearly. When language is nuanced,
the AI model handles interpretation intelligently.

---

## Why This Project Exists

Pure deep learning emotion classifiers often struggle with:
- Emotion overlap (joy vs love)
- Different word forms (frustrated, frustrating, frustration)
- Dataset imbalance causing biased predictions

This project solves these issues using a **hybrid AI approach**:
- A neural network learns emotional patterns from data
- Linguistic rules guide the model for clarity and robustness

The result is an AI system that is:
- Reliable
- Explainable
- Predictable
- Demo-ready

---

## Key Features

- LSTM-based emotion classification
- Stem-aware keyword guidance
- Single clear emotion output (no mixed emotions)
- Streamlit interactive demo
- Supported emotions:
  - Joy
  - Sadness
  - Anger
  - Fear
  - Love
  - Surprise

---

## How the System Works

1. User enters a sentence
2. Text is cleaned, tokenized, and normalized
3. The LSTM model predicts emotional context
4. A stem-aware keyword engine checks for strong emotional cues
5. Final emotion is selected using guided AI inference
6. One clear emotion is returned to the user

This design mirrors how real production NLP systems are built.

---

## Technologies Used

- Python
- TensorFlow / Keras
- NLTK
- Scikit-learn
- Streamlit
- NumPy
- Pandas

---

## How to Run This Project Locally

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/emotion-ai-project.git
cd emotion-ai-project
```
### Step 2: Create and Activate Virtual Environment (Recommended)

```bash
python -m venv venv
```
### Windows

```bash
venv\Scripts\activate
```

### Linux/MacOs

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit App

```bash
cd app
streamlit run emotion_ai_app.py
```

### Example Inputs and Outputs

I feel very sad and lonely today      → SADNESS
I love this project so much           → LOVE
This is so frustrating               → ANGER
I am scared about the future          → FEAR
I am very happy today                 → JOY
I did not expect this at all          → SURPRISE

## Why This Is an AI-Based System

- Uses a trained LSTM neural network
- Learns emotional patterns from real data
- Applies linguistic constraints for robustness
- Handles unseen word variations using stemming
- Makes decisions based on learned representations

-This is guided AI inference, not rule-only logic.

## Limitations

 - Emotion is subjective and context-dependent
 - Sarcasm and complex emotions require larger models
 - Model performance depends on dataset quality

-These limitations are acknowledged intentionally.

## Future Improvements

- Larger and more balanced datasets
- Transformer-based models (BERT)
- Multi-label emotion detection
- Cloud deployment and API support
- Emotion-aware chatbot integration


