"""Offline email classification demo using the project's saved pipeline."""

from pathlib import Path
from time import perf_counter
import json
import warnings

import joblib
import numpy as np
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted


PROJECT_PATH = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_PATH / "models" / "spam_pipeline.joblib"
METADATA_PATH = PROJECT_PATH / "models" / "spam_pipeline_metadata.json"

st.set_page_config(page_title="Email Spam Detection", page_icon="✉️", layout="centered")
st.markdown("""+<style>
.email-header {padding: 1rem 0 1.5rem;}
.email-eyebrow {color: #7184a4; font-size: .78rem; font-weight: 700;
                letter-spacing: .14em; margin-bottom: .7rem;}
.email-header h1 {font-size: clamp(1.9rem, 5vw, 2.65rem); letter-spacing: -.04em;}
.email-subtitle {opacity: .78; line-height: 1.7;}
.email-result {border: 1px solid; border-radius: 16px; padding: 1.3rem 1.4rem; margin: .6rem 0 1.3rem;}
.email-result h3 {margin: 0; font-size: 1.25rem; color: inherit;}
.email-result p {margin: .6rem 0 0; opacity: .85;}
.email-ham {border-color: #348864; background: rgba(52,136,100,.10);}
.email-spam {border-color: #c36c40; background: rgba(195,108,64,.10);}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline(path, modified_time):
    """The file timestamp refreshes the cache when the project model changes."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        pipeline = joblib.load(path)
    if not isinstance(pipeline, Pipeline):
        raise ValueError("The saved object must be a scikit-learn Pipeline.")
    if list(pipeline.named_steps) != ["vectorizer", "classifier"]:
        raise ValueError("The pipeline must contain vectorizer and classifier steps.")
    vectorizer = pipeline.named_steps["vectorizer"]
    classifier = pipeline.named_steps["classifier"]
    if not isinstance(vectorizer, TfidfVectorizer) or not isinstance(classifier, LinearSVC):
        raise ValueError("Expected TF-IDF and Linear SVM.")
    check_is_fitted(vectorizer, ["vocabulary_", "idf_"])
    check_is_fitted(classifier, ["coef_", "classes_"])
    if not np.array_equal(classifier.classes_, [0, 1]):
        raise ValueError("Expected Ham = 0 and Spam = 1.")
    return pipeline


def clear_result():
    st.session_state.pop("result", None)


def clear_email():
    st.session_state["email_text"] = ""
    clear_result()


with st.sidebar:
    st.markdown("### ✉️ About This Project")
    st.caption("UNIVERSITY MACHINE LEARNING FINAL PROJECT")
    st.write("**Project:** Email Spam Detection")
    st.write("**Selected model:** Linear SVM")
    st.write("**Feature extraction:** TF-IDF")
    st.write("**Framework:** Streamlit")
    st.divider()
    st.caption("This application is an educational demonstration. Predictions may be incorrect and should not be used as the sole basis for security decisions.")

st.markdown("""
<header class="email-header">
  <div class="email-eyebrow">✉ &nbsp; MACHINE LEARNING · EMAIL ANALYSIS</div>
  <h1>Email Spam Detection</h1>
  <div class="email-subtitle">AI-powered email classification using Linear SVM and TF-IDF.</div>
</header>
""", unsafe_allow_html=True)
st.write("Enter an email message below to check whether it is classified as Spam or Ham.")

metadata = {}
metadata_warning = None
try:
    with METADATA_PATH.open(encoding="utf-8") as file:
        metadata = json.load(file)
    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object.")
except (OSError, ValueError):
    metadata = {}
    metadata_warning = "Optional training metadata is unavailable. Email analysis can still work."

try:
    pipeline = load_pipeline(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
except FileNotFoundError:
    st.error("Saved model not found. Run notebooks/05_final_model_training.ipynb to create models/spam_pipeline.joblib, then restart this app.")
    st.stop()
except InconsistentVersionWarning:
    version = metadata.get("library_versions", {}).get("scikit-learn", "the model's training version")
    st.error(f"The model requires a compatible environment. Install scikit-learn {version} and restart the app.")
    st.stop()
except Exception:
    st.error("The saved pipeline could not be loaded or validated. Check models/spam_pipeline.joblib and use the library versions recorded in its metadata.")
    st.stop()

with st.container(border=True):
    st.markdown("### Your email")
    email_text = st.text_area(
        "Email content", key="email_text", height=280, on_change=clear_result,
        placeholder="Subject: Important Account Update\n\nHello,\nWe would like to inform you about...",
        help="Paste the subject and message. Counters update when you leave the field or press Ctrl+Enter."
    )
    st.caption(f"{len(email_text):,} characters · {len(email_text.split()):,} words")
    analyze_column, clear_column = st.columns([3, 1])
    analyze = analyze_column.button("Analyze Email", type="primary", use_container_width=True)
    clear_column.button("Clear", on_click=clear_email, use_container_width=True)

if analyze:
    clear_result()
    if not email_text.strip():
        st.warning("Please enter an email message before analyzing it.")
    else:
        try:
            # Preserve the entered text; strip is used only to validate blank input.
            start = perf_counter()
            prediction = pipeline.predict([email_text])
            scores = pipeline.decision_function([email_text])
            elapsed_ms = (perf_counter() - start) * 1000
            label = int(prediction[0])
            score = float(scores[0])
            if label not in [0, 1] or not np.isfinite(score):
                raise ValueError("Unexpected model output.")
            st.session_state["result"] = {
                "text": email_text, "label": label, "score": score,
                "milliseconds": elapsed_ms, "words": len(email_text.split()),
                "characters": len(email_text)
            }
        except Exception:
            st.error("This email could not be analyzed. Check the saved model and environment, then try again.")

result = st.session_state.get("result")
if result and result["text"] == email_text:
    is_spam = result["label"] == 1
    title = "⚠ SPAM — Potential Unwanted Email" if is_spam else "✓ HAM — Likely Legitimate Email"
    accent = "email-spam" if is_spam else "email-ham"
    # Only fixed app text enters HTML, never user email content.
    st.markdown(f'<section class="email-result {accent}"><h3>{title}</h3><p>Classification complete. Review the message before taking action.</p></section>', unsafe_allow_html=True)
    with st.container(border=True):
        left, right = st.columns(2)
        left.metric("Prediction", "Spam" if is_spam else "Ham")
        right.metric("SVM decision score", f'{result["score"]:.4f}')
        first, second, third = st.columns(3)
        first.metric("Prediction time", f'{result["milliseconds"]:.2f} ms')
        second.metric("Words", f'{result["words"]:,}')
        third.metric("Characters", f'{result["characters"]:,}')
    with st.expander("What does the decision score mean?"):
        st.write("The decision score indicates which side of the classification boundary the email falls on. Positive values favor Spam, while negative values favor Ham. Scores closer to zero are nearer the decision boundary.")
        st.caption("The score is not a probability. Timing includes predict and decision_function, including their text transformations; it excludes loading and rendering.")
else:
    st.caption("Ready when you are. Paste a message and select Analyze Email.")

with st.expander("Model Information"):
    st.write("Email Text → TF-IDF Vectorizer → Linear SVM → Spam/Ham Prediction")
    if metadata_warning:
        st.info(metadata_warning)
    st.write("**Model:** Linear SVM · **Feature extraction:** TF-IDF")
    for label, field in [
        ("Training samples", "training_samples"), ("Learned TF-IDF features", "tfidf_features"),
        ("Training date (UTC)", "training_finished_at_utc"),
        ("Training duration (seconds)", "training_duration_seconds"),
        ("Actual training iterations", "actual_iterations")
    ]:
        st.write(f"**{label}:** {metadata.get(field, 'Not available')}")

st.caption("Offline demonstration · Submitted email text stays in this session and is not saved to disk or sent to an external service.")
