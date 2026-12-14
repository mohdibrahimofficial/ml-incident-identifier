"""Build the similar-incident search index and look up similar past tickets."""
import pathlib

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from clean import clean_text

ROOT = pathlib.Path(__file__).resolve().parent.parent
encoder = SentenceTransformer("all-MiniLM-L6-v2")

# 1) Turn every past (resolved) incident into a meaning vector, once
past = pd.read_csv(ROOT / "data/processed/train.csv")
vectors = encoder.encode(past["text"].tolist(), batch_size=64,
                         normalize_embeddings=True, show_progress_bar=True)
np.save(ROOT / "models/incident_vectors.npy", vectors)
past[["ticket_id", "short_description", "category", "assignment_group",
      "resolution_notes"]].to_csv(ROOT / "models/incident_index.csv", index=False)


# 2) For a new ticket, find the 5 closest past incidents
def find_similar(new_ticket, k=5):
    query = encoder.encode([clean_text(new_ticket)], normalize_embeddings=True)[0]
    scores = vectors @ query                    # cosine similarity with every past ticket
    best = np.argsort(-scores)[:k]              # positions of the k highest scores
    result = past.iloc[best][["short_description", "resolution_notes"]].copy()
    result["similarity"] = scores[best].round(3)
    return result


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_colwidth", 70)
    print(find_similar("users cannot sign in to payroll portal, password rejected"))
