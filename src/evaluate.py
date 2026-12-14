"""Step 8 - Evaluate saved models: reports, confusion matrix, Precision@5, real Zenodo tickets.

Output is printed and also saved to reports/evaluation.txt.
"""
import contextlib
import io
import json
import pathlib

import joblib
import matplotlib
matplotlib.use("Agg")                                     # save charts as image files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score

from clean import clean_text

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

# Zenodo "Classification of IT Support Tickets" ships as X_*.csv (id, text) and
# y_*.csv (id, category_truth). We never train on it, so train+test = 2,229 real tickets.
# Only categories that clearly match ours are scored; the rest (O365, EOL,
# Computer-Services, Support general) have no counterpart in application support.
ZENODO_MAP = {"Active Directory": "Login/Access",     # accounts, user creation/removal
              "Fileservice": "Login/Access",          # file-share permission requests
              "Software": "Application Error"}        # software problems / installs

test = pd.read_csv(ROOT / "data/processed/test.csv")
unseen = pd.read_csv(ROOT / "data/processed/test_unseen.csv")
category_model = joblib.load(ROOT / "models/category_lr.joblib")
priority_model = joblib.load(ROOT / "models/priority_lr.joblib")
team_model = joblib.load(ROOT / "models/team_lr.joblib")
summary = []                  # rows for the final comparison table


def run():
    # 1) Full report (precision, recall, F1 per category) on both test sets
    for name, df in [("normal test", test), ("unseen-scenario test", unseen)]:
        pred = category_model.predict(df["text"])
        print(f"\n=== Category (TF-IDF + LR) - {name} ===")
        print(classification_report(df["category"], pred, zero_division=0))
        summary.append({"model": "TF-IDF + LR", "task": "category", "test_set": name,
                        "macro_f1": round(f1_score(df["category"], pred, average="macro"), 3)})

    # Priority and team on both sets
    for name, df in [("normal test", test), ("unseen-scenario test", unseen)]:
        rep = classification_report(df["priority"], priority_model.predict(df["text"]),
                                    output_dict=True, zero_division=0)
        summary.append({"model": "TF-IDF + LR (balanced)", "task": "priority", "test_set": name,
                        "macro_f1": round(rep["macro avg"]["f1-score"], 3),
                        "P1_recall": round(rep.get("P1", {}).get("recall", float("nan")), 3)})
        proba = team_model.predict_proba(df["text"])
        top3 = team_model.classes_[np.argsort(proba, axis=1)[:, ::-1][:, :3]]
        truth = df["assignment_group"].to_numpy()
        summary.append({"model": "TF-IDF + LR", "task": "team", "test_set": name,
                        "top1_acc": round((top3[:, 0] == truth).mean(), 3),
                        "top3_acc": round((top3 == truth[:, None]).any(axis=1).mean(), 3)})

    # 2) Confusion matrix: which categories get mixed up
    ConfusionMatrixDisplay.from_predictions(unseen["category"], category_model.predict(unseen["text"]),
                                            xticks_rotation=45, cmap="Blues")
    plt.title("Category - unseen-scenario test")
    plt.gcf().set_size_inches(9, 8)
    plt.tight_layout()
    plt.savefig(REPORTS / "confusion_category_unseen.png", dpi=150)
    plt.close()
    print("Saved reports/confusion_category_unseen.png")

    # DistilBERT results, if a model was trained (Step 6)
    for path in sorted(REPORTS.glob("distilbert_*.json")):
        d = json.loads(path.read_text())
        for test_set, key in [("normal test", "test_macro_f1"), ("unseen-scenario test", "unseen_macro_f1")]:
            summary.append({"model": "DistilBERT" + (" (weighted)" if d["weighted"] else ""),
                            "task": d["label"].replace("assignment_group", "team"),
                            "test_set": test_set, "macro_f1": d[key]})

    # 3) Precision@5 for similar-incident search (automatic version)
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = np.load(ROOT / "models/incident_vectors.npy")
    past = pd.read_csv(ROOT / "models/incident_index.csv")
    past_res = past["resolution_notes"].to_numpy(dtype=object)
    for name, df in [("normal test", test), ("unseen-scenario test", unseen)]:
        q = encoder.encode(df["text"].tolist(), normalize_embeddings=True, batch_size=64)
        p5 = precision_at_5(q, vectors, df["resolution_notes"].to_numpy(dtype=object), past_res)
        print(f"Sentence-BERT Precision@5 on {name}: {p5:.3f}")
        summary.append({"model": "Sentence-BERT", "task": "similar (P@5, same fix)",
                        "test_set": name, "precision_at_5": round(p5, 3)})
    # Category agreement of the 5 neighbours: useful on unseen scenarios, whose exact fix
    # never appears in the index, so "same fix" is impossible there by design.
    q = encoder.encode(unseen["text"].tolist(), normalize_embeddings=True, batch_size=64)
    p5c = precision_at_5(q, vectors, unseen["category"].to_numpy(dtype=object),
                         past["category"].to_numpy(dtype=object))
    print(f"Sentence-BERT Precision@5 (same category) on unseen-scenario test: {p5c:.3f}")
    summary.append({"model": "Sentence-BERT", "task": "similar (P@5, same category)",
                    "test_set": "unseen-scenario test", "precision_at_5": round(p5c, 3)})

    # 4) Real-ticket test (Zenodo)
    zenodo_test()

    table = pd.DataFrame(summary)
    print("\n=== Summary ===")
    print(table.to_string(index=False))
    table.to_csv(REPORTS / "results_summary.csv", index=False)


def precision_at_5(query_vectors, index_vectors, query_labels, index_labels):
    """Share of the 5 retrieved past tickets that are relevant (same label)."""
    scores = query_vectors @ index_vectors.T
    top5 = np.argsort(-scores, axis=1)[:, :5]
    return (index_labels[top5] == query_labels[:, None]).mean()


def zenodo_test():
    folder = ROOT / "data/raw/zenodo"
    parts = []
    for s in ["train", "test"]:
        x, y = folder / f"X_{s}.csv", folder / f"y_{s}.csv"
        if x.exists() and y.exists():
            parts.append(pd.read_csv(x).merge(pd.read_csv(y), on="id"))
    if not parts:
        print("\nZenodo test skipped: X_*.csv / y_*.csv not in data/raw/zenodo/ (see Step 2c).")
        return
    z = pd.concat(parts, ignore_index=True)
    print(f"\n=== Zenodo real tickets ({len(z):,}) ===")
    print(z["category_truth"].value_counts().to_string())
    z = z[z["category_truth"].isin(ZENODO_MAP)].copy()
    z["text"] = z["text"].apply(clean_text)
    z["our_category"] = z["category_truth"].map(ZENODO_MAP)
    pred = category_model.predict(z["text"])
    labels = sorted(z["our_category"].unique())
    print(f"{len(z)} mapped real tickets")
    print(classification_report(z["our_category"], pred, labels=labels, zero_division=0))
    summary.append({"model": "TF-IDF + LR", "task": "category", "test_set": "Zenodo real tickets",
                    "macro_f1": round(f1_score(z["our_category"], pred, labels=labels, average="macro"), 3)})


if __name__ == "__main__":
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            buf.write(s)
            return __import__("sys").__stdout__.write(s)

    with contextlib.redirect_stdout(Tee()):
        run()
    (REPORTS / "evaluation.txt").write_text(buf.getvalue(), encoding="utf-8")
    print("Saved reports/evaluation.txt")
