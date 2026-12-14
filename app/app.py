"""Incident Triage Assistant - Streamlit analyst screen.

    streamlit run app/app.py
"""
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
from clean import clean_text                      # same cleaning as in training

THRESHOLD = 0.60                                  # below this, ask for manual review
DISTILBERT_DIR = ROOT / "models/distilbert_category"


@st.cache_resource                                # load models once, not on every click
def load_models():
    from sentence_transformers import SentenceTransformer
    return {"category": joblib.load(ROOT / "models/category_lr.joblib"),
            "priority": joblib.load(ROOT / "models/priority_lr.joblib"),
            "team": joblib.load(ROOT / "models/team_lr.joblib"),
            "encoder": SentenceTransformer("all-MiniLM-L6-v2"),
            "vectors": np.load(ROOT / "models/incident_vectors.npy"),
            "past": pd.read_csv(ROOT / "models/incident_index.csv")}


@st.cache_resource
def load_distilbert():
    from transformers import pipeline
    return pipeline("text-classification", model=str(DISTILBERT_DIR))


def top_k(model, text, k):
    """The k most likely labels with their probabilities."""
    proba = model.predict_proba([text])[0]
    order = np.argsort(proba)[::-1][:k]
    return [(model.classes_[i], float(proba[i])) for i in order]


st.set_page_config(page_title="Incident Triage Assistant", layout="wide")
st.title("Incident Triage Assistant")
st.caption("Suggestions only. The analyst makes the final decision.")
m = load_models()

use_bert = False
if DISTILBERT_DIR.exists():
    use_bert = st.sidebar.toggle("Use DistilBERT for category", value=False)
st.sidebar.caption(f"Manual-review threshold: {THRESHOLD:.0%}")

short = st.text_input("Short description")
details = st.text_area("Description (optional)")

if st.button("Analyse ticket") and short.strip():
    text = clean_text(short + " " + details)
    if use_bert:
        result = load_distilbert()(text)[0]       # e.g. {'label': 'Database Error', 'score': 0.91}
        category, cat_conf = result["label"], result["score"]
    else:
        category, cat_conf = top_k(m["category"], text, 1)[0]
    priority, pri_conf = top_k(m["priority"], text, 1)[0]
    teams = top_k(m["team"], text, 3)

    c1, c2, c3 = st.columns(3)
    c1.metric("Category", category)
    c1.caption(f"Confidence {cat_conf:.0%}")
    c2.metric("Priority", priority)
    c2.caption(f"Confidence {pri_conf:.0%}")
    c3.metric("Best team", teams[0][0])
    c3.caption(f"Confidence {teams[0][1]:.0%}")

    if min(cat_conf, pri_conf, teams[0][1]) < THRESHOLD:
        st.warning("Low confidence: needs manual review.")
    if priority in ("P1", "P2"):
        st.error(f"{priority}: high priority. Follow the major-incident process.")

    st.subheader("Top 3 teams")
    st.table(pd.DataFrame(teams, columns=["Team", "Probability"]))

    st.subheader("Similar past incidents")
    query = m["encoder"].encode([text], normalize_embeddings=True)[0]
    scores = m["vectors"] @ query
    best = np.argsort(-scores)[:5]
    similar = m["past"].iloc[best][["short_description", "resolution_notes"]].copy()
    similar["similarity"] = scores[best].round(3)
    st.dataframe(similar, width="stretch")

# Batch mode: classify a whole CSV of tickets at once
st.divider()
st.subheader("Batch mode")
file = st.file_uploader("Upload a CSV with a 'short_description' column", type="csv")
if file:
    df = pd.read_csv(file)
    if "short_description" not in df.columns:
        st.error("The CSV needs a 'short_description' column.")
    else:
        texts = df["short_description"].astype(str).apply(clean_text)
        df["pred_category"] = m["category"].predict(texts)
        df["pred_priority"] = m["priority"].predict(texts)
        df["pred_team"] = m["team"].predict(texts)
        df["needs_review"] = np.minimum.reduce([
            m["category"].predict_proba(texts).max(axis=1),
            m["priority"].predict_proba(texts).max(axis=1),
            m["team"].predict_proba(texts).max(axis=1)]) < THRESHOLD
        st.dataframe(df, width="stretch")
        st.download_button("Download predictions", df.to_csv(index=False), "predictions.csv")
