"""Train and compare baseline models: TF-IDF + four classic classifiers."""
import pathlib

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = pathlib.Path(__file__).resolve().parent.parent
train = pd.read_csv(ROOT / "data/processed/train.csv")
test = pd.read_csv(ROOT / "data/processed/test.csv")
unseen = pd.read_csv(ROOT / "data/processed/test_unseen.csv")
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)


def tfidf():
    # words and two-word phrases; ignore words seen in fewer than 2 tickets
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Linear SVM": LinearSVC(),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
}

# ---------- A) Category: compare the four models ----------
rows = []
for name, clf in models.items():
    pipe = make_pipeline(tfidf(), clf)
    cv = cross_val_score(pipe, train["text"], train["category"], cv=5, scoring="f1_macro")
    pipe.fit(train["text"], train["category"])
    rows.append({"model": name,
                 "cv_macro_f1": round(cv.mean(), 3),
                 "test_macro_f1": round(f1_score(test["category"], pipe.predict(test["text"]), average="macro"), 3),
                 "unseen_macro_f1": round(f1_score(unseen["category"], pipe.predict(unseen["text"]), average="macro"), 3)})
results = pd.DataFrame(rows)
print(results.to_string(index=False))
results.to_csv(ROOT / "reports/baseline_category_results.csv", index=False)

best = make_pipeline(tfidf(), LogisticRegression(max_iter=2000)).fit(train["text"], train["category"])
joblib.dump(best, ROOT / "models/category_lr.joblib")

# ---------- B) Priority: class weights so rare P1/P2 count more ----------
for weights in [None, "balanced"]:
    pri = make_pipeline(tfidf(), LogisticRegression(max_iter=2000, class_weight=weights))
    pri.fit(train["text"], train["priority"])
    report = classification_report(test["priority"], pri.predict(test["text"]), output_dict=True, zero_division=0)
    print(f"priority class_weight={weights}: macro F1={report['macro avg']['f1-score']:.3f}",
          f"P1 recall={report['P1']['recall']:.3f}  P2 recall={report['P2']['recall']:.3f}")
joblib.dump(pri, ROOT / "models/priority_lr.joblib")        # the balanced version is kept

# ---------- C) Assignment group: top-3 recommendation ----------
team = make_pipeline(tfidf(), LogisticRegression(max_iter=2000)).fit(train["text"], train["assignment_group"])
proba = team.predict_proba(test["text"])
top3 = np.argsort(proba, axis=1)[:, ::-1][:, :3]          # 3 most likely teams per ticket
classes = team.classes_
hit = [test["assignment_group"].iloc[i] in classes[top3[i]] for i in range(len(test))]
print(f"team top-1 accuracy={np.mean(classes[top3[:, 0]] == test['assignment_group'].values):.3f}",
      f"top-3 accuracy={np.mean(hit):.3f}")
joblib.dump(team, ROOT / "models/team_lr.joblib")
