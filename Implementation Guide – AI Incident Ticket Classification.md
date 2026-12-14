# Implementation Guide – AI Incident Ticket Classification

Nov 26, 2026 · @Mohammed Ibrahim

This guide shows how the system will be built from start to finish: where the data comes from, how the models are trained, which platforms are used, and the code for every step, with a plain-language explanation under each code block. Everything uses free tools: Python on a laptop, Google Colab for GPU training, GitHub for code, and Streamlit for the app.

## At a glance

&#91;embedded content: end-to-end pipeline · 4 data sources, 4 models, 1 screen\]

All four datasets go through the same cleaning step. Three models and a similarity search then score each new ticket, and the analyst sees everything on one screen and makes the final decision. The Zenodo real tickets are only ever used for testing, never for training.

## Platforms and tools

Most work runs on a normal laptop. Only DistilBERT training needs a GPU, and Google Colab provides one for free.

| Stage | Where it runs | Main tools | Cost |
| --- | --- | --- | --- |
| Write and store code | Laptop (VS Code) + GitHub | Python 3.10 or newer, Git | Free |
| Download and explore data | Laptop or Colab | pandas, Hugging Face `datasets`, Jupyter notebooks | Free |
| Create synthetic dataset | Laptop | Python script (no special library) | Free |
| Clean, mask and split data | Laptop | pandas, regular expressions, scikit-learn | Free |
| Baseline models | Laptop (CPU is enough) | scikit-learn | Free |
| DistilBERT fine-tuning | Google Colab with a T4 GPU | Hugging Face `transformers`, PyTorch | Free tier |
| Similar-incident search | Laptop or Colab | `sentence-transformers` | Free |
| Analyst app | Laptop; optionally Streamlit Community Cloud for a shareable link | Streamlit | Free |

**Why these choices:**

- **Python** is the standard language for machine learning, and every library needed is free.
- **Colab** gives a free GPU in the browser, with nothing to install.
- **GitHub** keeps every version of the code and makes the project easy for examiners to review.
- **Streamlit** turns a Python script into a web page without any web development.

**Project folder structure**

```
incident-triage/
├── data/
│   ├── raw/            # public datasets exactly as downloaded
│   ├── synthetic/      # our generated incidents
│   └── processed/      # cleaned data and train/test splits
├── notebooks/
│   ├── 01_explore_data.ipynb
│   ├── 02_baselines.ipynb
│   ├── 03_distilbert_colab.ipynb
│   └── 04_evaluation.ipynb
├── src/
│   ├── download_data.py
│   ├── generate_synthetic.py
│   ├── clean.py
│   ├── split.py
│   ├── train_baselines.py
│   ├── build_index.py
│   └── evaluate.py
├── models/             # saved trained models
├── app/
│   └── app.py          # Streamlit analyst screen
├── requirements.txt
└── README.md
```

Each step below says which file it lives in. Notebooks are for exploring and showing results; the `src/` scripts are the clean, repeatable versions.

## Step 1 – Setting up the environment

This takes about 30 minutes and is done once, in Week 2.

**On the laptop**

1. Install **Python 3.10 or newer** from python.org, plus **VS Code** and **Git**.
2. Create a free **GitHub** account and a new repository called `incident-triage`.
3. In a terminal, set up the project:

```bash
git clone https://github.com/<your-username>/incident-triage.git
cd incident-triage
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac / Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists every library the project needs:

```
pandas
numpy
scikit-learn
joblib
matplotlib
datasets
torch
transformers
accelerate
sentence-transformers
streamlit
```

**What this does:** `venv` creates a private "box" of Python libraries just for this project, so it can't clash with anything else on the laptop. `pip install` downloads all the libraries in the list into that box.

**On Google Colab (for GPU training)**

1. Go to colab.research.google.com and sign in with a Google account.
2. Open a new notebook, then **Runtime → Change runtime type → T4 GPU**.
3. Run this in the first cell:

```python
!pip install -q transformers datasets accelerate sentence-transformers
import torch
print("GPU available:", torch.cuda.is_available())

from google.colab import drive
drive.mount('/content/drive')   # saves data and models to Google Drive
```

**What this does:** installs the AI libraries on Google's computer, checks the free GPU is switched on, and connects Google Drive so the data and trained models aren't lost when the Colab session ends.

## Step 2 – Getting the public data

Three free datasets are used, and each has a different job. No company data is used.

| Dataset | What's inside | How we use it | Licence |
| --- | --- | --- | --- |
| UCI incident management event log | 24,918 ServiceNow incidents with impact, urgency, priority, category, assignment group and reassignment count. Text fields were removed, and values are anonymised codes. | Study real priority and routing patterns; copy those patterns into our synthetic data | UCI repository terms; cite the dataset |
| Zenodo "Classification of IT Support Tickets" | 2,229 real IT support tickets in 7 categories, with personal data removed | **Real-world test set**, never used for training | CC BY 4.0 |
| Hugging Face "customer-support-tickets" | About 61,700 tickets with subject, body, queue, priority and language | Extra training examples for priority and queue (team) | CC BY-NC 4.0 (non-commercial; fine for study) |

**2a. UCI event log** (file: `src/download_data.py`)

Download `incident_event_log.csv` from the UCI page into `data/raw/uci/`, or fetch it with code:

```python
# pip install ucimlrepo
import pandas as pd
from ucimlrepo import fetch_ucirepo

uci = fetch_ucirepo(id=498)              # 498 = this dataset's UCI number
log = uci.data.original                  # every column as a pandas table
log.to_csv("data/raw/uci/incident_event_log.csv", index=False)

# The log has many rows per incident (one per update).
# Keep only the latest row of each incident:
log = log.sort_values(["number", "sys_mod_count"])
incidents = log.drop_duplicates("number", keep="last")
print(len(incidents), "incidents")      # expect 24,918

# 1) How common is each priority?
print(incidents["priority"].value_counts(normalize=True))
# 2) How do impact and urgency combine into priority?
print(pd.crosstab([incidents["impact"], incidents["urgency"]], incidents["priority"]))
# 3) What share of incidents were reassigned at least once?
print((incidents["reassignment_count"] > 0).mean())
```

**What this code does:** it downloads the incident log and keeps one row per incident, the final state. Then it answers three questions:

1. How rare are critical (P1) incidents?
2. Do impact and urgency really decide priority, as ITIL says?
3. How often are tickets passed to another team?

The answers become the **rules** for our synthetic dataset, so it behaves like real incident data. The numbers go into the Week 3 report.

**2b. Hugging Face tickets**

```python
from datasets import load_dataset

hf = load_dataset("Tobi-Bueck/customer-support-tickets", split="train").to_pandas()
hf = hf[hf["language"] == "en"]                          # English only
it_queues = ["Technical Support", "IT Support", "Product Support",
             "Service Outages and Maintenance"]
hf = hf[hf["queue"].isin(it_queues)]                     # IT-related tickets only
hf["text"] = hf["subject"].fillna("") + ". " + hf["body"].fillna("")
hf[["text", "queue", "priority"]].to_csv("data/raw/hf/hf_it_tickets.csv", index=False)
print(len(hf), "English IT tickets kept")
```

**What this code does:** it downloads the dataset straight from Hugging Face and keeps only English tickets from IT-related queues. It joins the subject and body into one `text` column, because that is what the models read, and saves it.

**2c. Zenodo real tickets**

Download the CSV from the Zenodo record (doi.org/10.5281/zenodo.7648117) into `data/raw/zenodo/`, then:

```python
z = pd.read_csv("data/raw/zenodo/<file name>.csv")
print(z.columns)               # check the real column names first
print(z.head())
print(z["<category column>"].value_counts())
```

**What this code does:** it opens the real tickets and prints their columns and categories, so we can decide how their 7 categories map onto ours. This set is put aside as the final real-world test. It is never used for training, so the test stays fair.

## Step 3 – Creating the synthetic dataset

Company tickets can't be used, so we write a program that creates realistic application-support incidents, each already labelled with its category, priority, team and fix. It works in four layers:

1. **Scenarios:** real problems seen in support work, such as "batch job failed" or "SSO login loop".
2. **Templates:** a sentence pattern for each scenario, with blanks like `{app}` filled in randomly.
3. **Variation:** informal starts and endings ("urgent:", "pls help") and the odd typo, so the text looks like real tickets.
4. **Labels:** the priority comes from the ITIL impact × urgency rule, and impact and urgency follow clues in the text ("for multiple users" means higher impact; "urgent" means higher urgency), just as an analyst would judge.

**The code** (file: `src/generate_synthetic.py`, tested and working; 3 scenarios per category shown, add more before final use):

```python
"""Create a labelled synthetic application-support incident dataset."""
import random
import pandas as pd

random.seed(42)  # same "random" data every run, so results can be repeated

APPS = ["Payroll portal", "Customer portal", "Billing system", "CRM", "HR app",
        "Order management", "Reporting dashboard", "Inventory system"]

# Each category: (default team, list of (ticket template, resolution note, base impact))
SCENARIOS = {
    "Login/Access": ("App Support L1", [
        ("Unable to login to {app}, getting 'invalid credentials'",
         "Password reset and account unlocked in AD.", "Medium"),
        ("{app} SSO redirect loop after entering password",
         "Cleared stale SSO session; user re-authenticated.", "Medium"),
        ("Need access to {app} reports module for new joiner",
         "Role added after manager approval.", "Low"),
    ]),
    "Batch Job Failure": ("App Support L2", [
        ("Nightly {job} job failed in {app}, status ABORTED",
         "Restarted job after clearing lock file; completed successfully.", "High"),
        ("{job} batch did not start as scheduled for {app}",
         "Scheduler agent restarted; job triggered manually.", "Medium"),
        ("{app} {job} job stuck in running state since morning",
         "Killed hung process and re-ran job with smaller batch size.", "Medium"),
    ]),
    "Performance/Slowness": ("App Support L2", [
        ("{app} is very slow, pages taking more than {secs} seconds to load",
         "High CPU on app server; restarted service and added alert.", "Medium"),
        ("Timeout error while generating report in {app}",
         "Query optimised and report timeout increased.", "Medium"),
        ("{app} hanging for all users in {site} office",
         "Load balancer node removed from pool; traffic normal.", "High"),
    ]),
    "Database Error": ("Database Team", [
        ("{app} showing ORA-{code} error on save",
         "Tablespace extended by DBA; saves working.", "Medium"),
        ("Deadlock errors in {app} logs, transactions failing",
         "Blocking session killed; index added to reduce locking.", "Medium"),
        ("{app} cannot connect to database, connection pool exhausted",
         "Connection pool size increased and leaking connections fixed.", "High"),
    ]),
    "Integration/API Error": ("Middleware/Integration Team", [
        ("Orders not flowing from {app} to SAP, API returns 500",
         "Restarted integration service; failed messages reprocessed.", "High"),
        ("{app} to payment gateway calls failing with timeout",
         "Firewall rule restored for gateway endpoint.", "High"),
        ("Message queue backlog for {app} interface growing",
         "Consumer service restarted; backlog cleared.", "Medium"),
    ]),
    "Application Error": ("App Support L2", [
        ("{app} throwing NullPointerException when clicking submit",
         "Hotfix deployed to handle empty field.", "Medium"),
        ("Error 'something went wrong' on {app} checkout page",
         "Corrupt cache cleared; issue resolved.", "Medium"),
        ("{app} upload feature not working after last release",
         "Rolled back faulty release; fix planned.", "Low"),
    ]),
    "Data Issue": ("App Support L1", [
        ("Wrong amount shown for invoice in {app}",
         "Data corrected via approved script.", "Low"),
        ("Duplicate customer records appearing in {app}",
         "Duplicates merged; validation rule added.", "Low"),
        ("{app} report missing yesterday's data",
         "Data load re-run for missing date.", "Medium"),
    ]),
}
# Categories whose incidents are sometimes handled by Infrastructure
INFRA_SHARE = {"Performance/Slowness": 0.25, "Integration/API Error": 0.15}

JOBS = ["EOD settlement", "payroll export", "invoice generation", "data sync"]
SITES = ["Bangalore", "Chennai", "Riyadh", "Pune"]

# Informal ways real users write
PREFIXES = ["", "", "", "", "urgent: ", "hi team, ", "pls check - ", "FYI "]
SUFFIXES = ["", "", "", "", " asap", " pls help", " since 9am", " for multiple users"]

# ITIL priority matrix: (impact, urgency) -> priority
PRIORITY = {("High", "High"): "P1", ("High", "Medium"): "P2", ("Medium", "High"): "P2",
            ("High", "Low"): "P3", ("Medium", "Medium"): "P3", ("Low", "High"): "P3",
            ("Medium", "Low"): "P4", ("Low", "Medium"): "P4", ("Low", "Low"): "P4"}


def make_typo(text):
    """Swap two neighbouring letters once, like a quick typing mistake."""
    if len(text) < 10 or random.random() > 0.15:
        return text
    i = random.randint(1, len(text) - 3)
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


LEVELS = ["Low", "Medium", "High"]


def shift(level, step):
    """Move a level up or down one step, staying within Low..High."""
    return LEVELS[max(0, min(2, LEVELS.index(level) + step))]


def make_incident(n):
    category = random.choice(list(SCENARIOS))
    team, templates = SCENARIOS[category]
    idx = random.randrange(len(templates))
    template, resolution, impact = templates[idx]
    if random.random() < INFRA_SHARE.get(category, 0):
        team = "Infrastructure Team"
    prefix, suffix = random.choice(PREFIXES), random.choice(SUFFIXES)
    short = template.format(app=random.choice(APPS), job=random.choice(JOBS),
                            secs=random.choice([10, 30, 60]), site=random.choice(SITES),
                            code=random.choice(["01653", "00060", "12541"]))
    text = make_typo(prefix + short + suffix)

    # Priority follows clues in the text, as it does in real triage
    if "multiple users" in suffix:
        impact = shift(impact, +1)                 # more people affected -> higher impact
    if "urgent" in prefix or "asap" in suffix:
        urgency = "High"
    else:
        urgency = random.choices(LEVELS, weights=[0.50, 0.42, 0.08])[0]
    if random.random() < 0.10:                     # 10% noise: analysts don't always agree
        impact = random.choice(LEVELS)
    return {"ticket_id": f"INC{100000 + n}", "short_description": text,
            "category": category, "impact": impact, "urgency": urgency,
            "priority": PRIORITY[(impact, urgency)], "assignment_group": team,
            "resolution_notes": resolution,
            "template_id": f"{category}#{idx}"}


if __name__ == "__main__":
    df = pd.DataFrame([make_incident(n) for n in range(5000)])
    df.to_csv("data/synthetic/synthetic_incidents.csv", index=False)
    print(df["category"].value_counts(), df["priority"].value_counts(normalize=True), sep="\n\n")
```

Run it with `python src/generate_synthetic.py`. A test run gave 5,000 incidents, roughly 700 per category, with P1 at about 9%: rare, like real life.

**What each part does, in plain words:**

- `random.seed(42)` makes the "random" choices the same every run, so anyone can re-create exactly the same dataset.
- `SCENARIOS` is the heart of the generator: for each category, the usual team, example ticket sentences, the fix that resolved them, and how serious each problem normally is (its base impact).
- `PREFIXES`, `SUFFIXES` and `make_typo` make tickets sound like real people wrote them: rushed, informal, sometimes misspelt.
- `PRIORITY` is the ITIL rule table: impact plus urgency gives P1–P4.
- `make_incident` builds one ticket: it picks a category and template, fills in the blanks, adds informal wording, decides impact and urgency from clues in the text, and looks up the priority. 10% random "noise" is added because real analysts don't always agree.
- `template_id` records which template made each ticket, so we can later test on templates the model never saw (Step 4).
- The last block makes 5,000 tickets and saves them as a CSV file.

**Making it realistic enough: important**

We tested this exact code with only 3 templates per category, and the models scored **100%** on tickets from templates they had seen but only **about 17%** on a template held back. With so few templates, the model learns the sentences by heart instead of the meaning. So before the real experiments:

- Write **8–10 scenarios per category**, each with **3–5 different wordings** taken from real support experience (no real names or company data).
- Optionally, use an AI assistant to reword templates into more variations, then check them by hand.
- Ask 2–3 support colleagues to rate a random sample of 100 tickets for realism, and fix anything that sounds fake.
- Always report results on **unseen templates** and **real Zenodo tickets**, not only on the easy, seen-template test.

## Step 4 – Cleaning, masking and splitting the data

Before any training, the text is tidied, personal details are hidden, and the data is divided so the models are always tested on tickets they have never seen.

**4a. Cleaning and masking** (file: `src/clean.py`)

```python
"""Clean ticket text and mask personal details."""
import re

MASKS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "[IP]"),
    (re.compile(r"\+?\d[\d\s-]{8,}\d"), "[PHONE]"),
]


def mask_pii(text):
    """Replace emails, IP addresses and phone numbers with tags."""
    for pattern, tag in MASKS:
        text = pattern.sub(tag, text)
    return text


def clean_text(text):
    """Lowercase, mask personal data, and tidy spaces."""
    text = str(text).lower()
    text = mask_pii(text)            # tags stay in capitals, e.g. [EMAIL]
    text = re.sub(r"\s+", " ", text).strip()
    return text
```

Tested example:

```
Input:  Hi team,  user john.doe@acme.com on 10.2.33.4 cannot LOGIN, call +91 98450 12345
Output: hi team, user [EMAIL] on [IP] cannot login, call [PHONE]
```

**What this code does:** each `re.compile(...)` line is a **pattern** (a regular expression) that recognises one kind of personal detail: an email, an IP address or a phone number. `mask_pii` swaps anything matching for a tag like `[EMAIL]`. `clean_text` also lowercases the text, so "LOGIN" and "login" count as the same word, and squeezes extra spaces. The public datasets are already anonymised; this is a safety net, and the same function is used later in the app.

**4b. Splitting** (file: `src/split.py`)

```python
"""Clean the synthetic data and create train / test / unseen-template test sets."""
import pandas as pd
from sklearn.model_selection import train_test_split
from clean import clean_text

df = pd.read_csv("data/synthetic/synthetic_incidents.csv")
df["text"] = df["short_description"].apply(clean_text)
df = df.drop_duplicates(subset=["text", "category", "priority", "assignment_group"])

# 1) Hold out one whole template per category: wording the model never sees
last_template = df.groupby("category")["template_id"].transform("max")
unseen = df[df["template_id"] == last_template]
rest = df[df["template_id"] != last_template]

# 2) Normal 80/20 split of the rest, keeping each category's share equal
train, test = train_test_split(rest, test_size=0.2, stratify=rest["category"], random_state=42)

for name, part in [("train", train), ("test", test), ("test_unseen", unseen)]:
    part.to_csv(f"data/processed/{name}.csv", index=False)
    print(name, len(part))
```

**What this code does:**

1. Cleans every ticket and removes exact duplicates. The small 3-template test run kept 3,855 of 5,000 tickets, which is another sign that more templates are needed.
2. Puts **one whole template per category** aside as `test_unseen`. These sentences are never seen in training, so this test shows whether the model understands meaning or has only memorised wording.
3. Splits the rest **80% for training and 20% for testing**. `stratify` keeps the same mix of categories in both parts, and `random_state=42` makes the split repeatable.

The result is three files in `data/processed/`: `train.csv` to learn from, `test.csv` for a normal check, and `test_unseen.csv` for a hard check. The Zenodo real tickets from Step 2 are the fourth and toughest test.

## Step 5 – Baseline models

Baselines are simple, fast models that set the score to beat. They run on a laptop CPU in seconds. Each model has two parts joined in a **pipeline**:

1. **TF-IDF** turns ticket text into numbers by scoring words: a word scores high when it is common in this ticket but rare in others.
2. A **classifier** learns which number patterns go with which label.

**The code** (file: `src/train_baselines.py`, tested and working)

```python
"""Train and compare baseline models: TF-IDF + four classic classifiers."""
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

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")
unseen = pd.read_csv("data/processed/test_unseen.csv")


def tfidf():
    # words and two-word phrases; ignore words seen in fewer than 2 tickets
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Linear SVM": LinearSVC(),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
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
print(pd.DataFrame(rows).to_string(index=False))

best = make_pipeline(tfidf(), LogisticRegression(max_iter=2000)).fit(train["text"], train["category"])
joblib.dump(best, "models/category_lr.joblib")

# ---------- B) Priority: class weights so rare P1/P2 count more ----------
for weights in [None, "balanced"]:
    pri = make_pipeline(tfidf(), LogisticRegression(max_iter=2000, class_weight=weights))
    pri.fit(train["text"], train["priority"])
    report = classification_report(test["priority"], pri.predict(test["text"]), output_dict=True, zero_division=0)
    print(f"priority class_weight={weights}: macro F1={report['macro avg']['f1-score']:.3f}",
          f"P1 recall={report['P1']['recall']:.3f}  P2 recall={report['P2']['recall']:.3f}")
joblib.dump(pri, "models/priority_lr.joblib")

# ---------- C) Assignment group: top-3 recommendation ----------
team = make_pipeline(tfidf(), LogisticRegression(max_iter=2000)).fit(train["text"], train["assignment_group"])
proba = team.predict_proba(test["text"])
top3 = np.argsort(proba, axis=1)[:, ::-1][:, :3]          # 3 most likely teams per ticket
classes = team.classes_
hit = [test["assignment_group"].iloc[i] in classes[top3[i]] for i in range(len(test))]
print(f"team top-1 accuracy={np.mean(classes[top3[:, 0]] == test['assignment_group'].values):.3f}",
      f"top-3 accuracy={np.mean(hit):.3f}")
joblib.dump(team, "models/team_lr.joblib")
```

**What each part does:**

- **`tfidf()`** sets up the word scoring. `ngram_range=(1, 2)` counts single words *and* two-word phrases such as "batch job" or "connection pool", which carry more meaning together.
- **The four `models`** are four different ways of learning: Logistic Regression (weighs each word), Linear SVM (draws boundaries between categories), Naive Bayes (word probabilities), and Random Forest (many small decision trees voting).
- **Part A** trains each model to predict the **category**. `cross_val_score(..., cv=5)` splits the training data into 5 parts and trains 5 times, testing on a different part each time, for a fairer score. Each model is then scored on the normal test set and the unseen-template test set.
- **Part B** predicts **priority** twice: without and with `class_weight="balanced"`. Balanced weighting tells the model that mistakes on rare classes (P1) cost more.
- **Part C** predicts the **assignment group**. `predict_proba` gives a probability for every team; the code takes the 3 highest and checks whether the right team is among them (**top-3 accuracy**).
- **`joblib.dump`** saves each trained model into `models/`, so the app can load it later without retraining.

**What the test run printed** (3-template demo data, for illustration only; the real results come from the full dataset in Weeks 5–6):

```
              model  cv_macro_f1  test_macro_f1  unseen_macro_f1
Logistic Regression          1.0            1.0            0.167
         Linear SVM          1.0            1.0            0.189
        Naive Bayes          1.0            1.0            0.186
      Random Forest          1.0            1.0            0.079
priority class_weight=None: macro F1=0.557 P1 recall=0.489  P2 recall=0.526
priority class_weight=balanced: macro F1=0.520 P1 recall=0.787  P2 recall=0.504
team top-1 accuracy=0.928 top-3 accuracy=1.000
```

Two lessons from this run:

- The perfect 1.0 on seen templates against about 0.17 on unseen ones proves the dataset needs many more templates (Step 3).
- **Class weights raised P1 recall from 0.49 to 0.79**, catching far more critical incidents for a small drop in overall F1. That's the trade-off the project argues is worth making.

## Step 6 – Fine-tuning DistilBERT on Google Colab

DistilBERT is a pre-trained language model: it has already read a huge amount of English and understands words in context. **Fine-tuning** gives it a short extra course on our task, here predicting the category of a ticket. This needs a GPU, so it runs on Google Colab.

**Before starting:** upload the `incident-triage` folder (at least `data/processed/`) to Google Drive, open `notebooks/03_distilbert_colab.ipynb` in Colab, choose a **T4 GPU**, and run the setup cell from Step 1.

**The code** (one Colab notebook; change `LABEL` to train each task)

```python
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback,
                          Trainer, TrainingArguments)

BASE = "/content/drive/MyDrive/incident-triage"
LABEL = "category"            # change to "priority" or "assignment_group"

train = pd.read_csv(f"{BASE}/data/processed/train.csv")
test = pd.read_csv(f"{BASE}/data/processed/test.csv")
unseen = pd.read_csv(f"{BASE}/data/processed/test_unseen.csv")

# Give every label a number, because the model works with numbers
labels = sorted(train[LABEL].unique())
label2id = {name: i for i, name in enumerate(labels)}
id2label = {i: name for name, i in label2id.items()}

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")


def to_dataset(df):
    ds = Dataset.from_dict({"text": df["text"].tolist(),
                            "label": df[LABEL].map(label2id).tolist()})
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=128), batched=True)


# Keep 10% of training data aside to watch progress during training
tr, val = train_test_split(train, test_size=0.1, stratify=train[LABEL], random_state=42)
train_ds, val_ds, test_ds, unseen_ds = map(to_dataset, [tr, val, test, unseen])

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=len(labels), id2label=id2label, label2id=label2id)


def compute_metrics(pred):
    preds = pred.predictions.argmax(-1)
    return {"accuracy": accuracy_score(pred.label_ids, preds),
            "macro_f1": f1_score(pred.label_ids, preds, average="macro")}


args = TrainingArguments(
    output_dir=f"{BASE}/checkpoints/{LABEL}",
    eval_strategy="epoch", save_strategy="epoch",     # check and save after every pass
    learning_rate=2e-5, num_train_epochs=4,
    per_device_train_batch_size=16, per_device_eval_batch_size=32,
    weight_decay=0.01, load_best_model_at_end=True,
    metric_for_best_model="macro_f1", save_total_limit=1,
    fp16=torch.cuda.is_available(), report_to="none", seed=42)

trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
trainer.train()

print("Normal test:", trainer.evaluate(test_ds))
print("Unseen-template test:", trainer.evaluate(unseen_ds))

trainer.save_model(f"{BASE}/models/distilbert_{LABEL}")
tok.save_pretrained(f"{BASE}/models/distilbert_{LABEL}")
```

**What each part does:**

- **`label2id`** gives every label a number (e.g. "Database Error" → 2), because the model works with numbers.
- **The tokenizer** (`tok`) splits text into the word pieces DistilBERT knows. `max_length=128` cuts very long tickets; ticket descriptions are usually far shorter.
- **`train_test_split(..., 0.1)`** keeps 10% of the training data as a **validation set**, a mini-exam taken after every pass ("epoch") to watch progress.
- **`TrainingArguments`** are the training settings:
  - `learning_rate=2e-5`: small steps, so the model adjusts without forgetting its English.
  - `num_train_epochs=4`: read the training data up to four times.
  - `fp16`: faster maths on the GPU.
  - `load_best_model_at_end` and `EarlyStoppingCallback`: keep the best version and stop early if the validation score stops improving, which prevents **overfitting** (memorising).
- **`trainer.train()`** does the learning. On a T4 GPU, a few thousand short tickets usually take only minutes.
- **`trainer.evaluate`** scores the model on the normal and the unseen-template test sets, and the last two lines save the model to Google Drive.

**For priority: add class weights.** Replace `Trainer` with this small subclass, so rare P1/P2 mistakes count more, as in Step 5:

```python
from sklearn.utils.class_weight import compute_class_weight

weights = compute_class_weight("balanced", classes=np.arange(len(labels)),
                               y=tr[LABEL].map(label2id))
CLASS_WEIGHTS = torch.tensor(weights, dtype=torch.float)


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels_ = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels_, weight=CLASS_WEIGHTS.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss
```

Then create `trainer = WeightedTrainer(...)` with the same arguments as before.

**If Colab shows an error:** older versions of the `transformers` library call `eval_strategy` `evaluation_strategy`, so rename it if Colab complains. If the session disconnects, the checkpoints saved in Google Drive let training resume with `trainer.train(resume_from_checkpoint=True)`.

## Step 7 – Similar-incident search with Sentence-BERT

This part works like a memory: for a new ticket, it finds the 5 past incidents that *mean* the same thing and shows how they were fixed. It uses **sentence embeddings**: every ticket is turned into a list of 384 numbers that captures its meaning, so similar meanings get similar numbers. We use the small, free model `all-MiniLM-L6-v2`, which runs fine on a laptop CPU.

**The code** (file: `src/build_index.py`)

```python
"""Build the similar-incident search index and look up similar past tickets."""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from clean import clean_text

encoder = SentenceTransformer("all-MiniLM-L6-v2")

# 1) Turn every past (resolved) incident into a meaning vector, once
past = pd.read_csv("data/processed/train.csv")
vectors = encoder.encode(past["text"].tolist(), batch_size=64,
                         normalize_embeddings=True, show_progress_bar=True)
np.save("models/incident_vectors.npy", vectors)
past[["ticket_id", "short_description", "category", "assignment_group",
      "resolution_notes"]].to_csv("models/incident_index.csv", index=False)


# 2) For a new ticket, find the 5 closest past incidents
def find_similar(new_ticket, k=5):
    query = encoder.encode([clean_text(new_ticket)], normalize_embeddings=True)[0]
    scores = vectors @ query                    # cosine similarity with every past ticket
    best = np.argsort(-scores)[:k]              # positions of the k highest scores
    result = past.iloc[best][["short_description", "resolution_notes"]].copy()
    result["similarity"] = scores[best].round(3)
    return result


if __name__ == "__main__":
    print(find_similar("users cannot sign in to payroll portal, password rejected"))
```

**What each part does:**

- **`SentenceTransformer("all-MiniLM-L6-v2")`** downloads the ready-made meaning model (about 90 MB) on the first run.
- **Part 1** converts every past incident into a meaning vector and saves them, so the expensive step happens once, not on every search. `normalize_embeddings=True` scales each vector to length 1, so a simple multiplication gives the **cosine similarity**.
- **`find_similar`** cleans and converts the new ticket the same way, then compares it with every past ticket in one step (`vectors @ query`). It returns the 5 highest, with their fixes and similarity scores (closer to 1 means more similar).
- **The example** at the bottom shows why this beats keyword search: "cannot sign in" and "password rejected" share almost no words with "unable to login, invalid credentials", but their meanings are close, so the right past fix is found.

Run it with `python src/build_index.py`. The two saved files, `incident_vectors.npy` and `incident_index.csv`, are what the app loads in Step 9.

## Step 8 – Evaluation

Evaluation proves how good the system is, on four tests of growing difficulty:

1. **Normal test:** templates seen in training, with different tickets.
2. **Unseen-template test:** wording never seen in training.
3. **Real tickets (Zenodo):** written by real users, never seen in training.
4. **Human check of the similar-incident suggestions.**

**8a. Reports and confusion matrix** (file: `src/evaluate.py`, tested and working)

```python
"""Evaluate saved models: reports, confusion matrix, Precision@5."""
import os
import joblib
import matplotlib
matplotlib.use("Agg")                                     # save charts as image files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

test = pd.read_csv("data/processed/test.csv")
unseen = pd.read_csv("data/processed/test_unseen.csv")
category_model = joblib.load("models/category_lr.joblib")

# 1) Full report (precision, recall, F1 per category) on both test sets
for name, df in [("normal test", test), ("unseen-template test", unseen)]:
    print(f"\n=== Category - {name} ===")
    print(classification_report(df["category"], category_model.predict(df["text"]), zero_division=0))

# 2) Confusion matrix: which categories get mixed up
os.makedirs("reports", exist_ok=True)
ConfusionMatrixDisplay.from_predictions(unseen["category"], category_model.predict(unseen["text"]),
                                        xticks_rotation=45, cmap="Blues")
plt.tight_layout()
plt.savefig("reports/confusion_category_unseen.png", dpi=150)


# 3) Precision@5 for similar-incident search (automatic version)
def precision_at_5(query_vectors, index_vectors, query_labels, index_labels):
    """Share of the 5 retrieved past tickets that are relevant (same resolution)."""
    scores = query_vectors @ index_vectors.T
    top5 = np.argsort(-scores, axis=1)[:, :5]
    return (index_labels[top5] == query_labels[:, None]).mean()


from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("all-MiniLM-L6-v2")
vectors = np.load("models/incident_vectors.npy")
past = pd.read_csv("models/incident_index.csv")
query_vectors = encoder.encode(unseen["text"].tolist(), normalize_embeddings=True)
p5 = precision_at_5(query_vectors, vectors,
                    unseen["resolution_notes"].to_numpy(dtype=object),
                    past["resolution_notes"].to_numpy(dtype=object))
print(f"Sentence-BERT Precision@5 on unseen templates: {p5:.3f}")
```

**What this code does:**

- **`classification_report`** prints precision, recall and F1 for every category, plus the macro average. These numbers go straight into the results tables of the weekly updates and the report.
- **`ConfusionMatrixDisplay`** draws a grid showing which categories the model confuses with which, and saves it as an image for the report.
- **`precision_at_5`** checks the similar-incident search automatically: for each test ticket, how many of the 5 suggested past tickets had the same fix. On synthetic data, "same resolution note" is a fair stand-in for "useful".

**8b. Real-ticket test (Zenodo)**

The Zenodo categories are different from ours, so first map the ones that clearly match, and leave the rest out of this test:

```python
from clean import clean_text

z = pd.read_csv("data/raw/zenodo/<file name>.csv")
MAP = {"<zenodo category for access problems>": "Login/Access",
       "<zenodo category for software errors>": "Application Error"}   # fill after Step 2c
z = z[z["<category column>"].isin(MAP)]
z["text"] = z["<text column>"].apply(clean_text)
z["our_category"] = z["<category column>"].map(MAP)
print(classification_report(z["our_category"], category_model.predict(z["text"]), zero_division=0))
```

**What this code does:** it translates the real tickets' categories into ours using the `MAP` table, then asks our model to classify them. The gap between this score and the synthetic-test score is the most honest measure of how well the project would work on real support tickets.

**8c. Human check of suggestions (Precision@5 on real tickets)**

For about 50 real tickets, run `find_similar` (Step 7) and record in a spreadsheet, for each of the 5 suggestions, *useful* (1) or *not useful* (0). Precision@5 is the average of all those 1s and 0s. The same sheet works for comparing Sentence-BERT with plain keyword (TF-IDF) search.

**Comparing the models:** put every model's macro F1 on all three tests side by side. Pick the final model on the **unseen-template and real-ticket** scores, not the easy normal test, and include P1 recall for priority.

## Step 9 – The Streamlit analyst app

The app is the screen an analyst would use. They type a ticket and see the predicted category, priority and top 3 teams, each with confidence, plus the 5 most similar past incidents and their fixes. Low-confidence results are flagged for manual review. Streamlit turns this Python file into a web page, with no web development needed.

**The code** (file: `app/app.py`)

```python
"""Incident Triage Assistant - Streamlit analyst screen."""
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


@st.cache_resource                                # load models once, not on every click
def load_models():
    from sentence_transformers import SentenceTransformer
    return {"category": joblib.load(ROOT / "models/category_lr.joblib"),
            "priority": joblib.load(ROOT / "models/priority_lr.joblib"),
            "team": joblib.load(ROOT / "models/team_lr.joblib"),
            "encoder": SentenceTransformer("all-MiniLM-L6-v2"),
            "vectors": np.load(ROOT / "models/incident_vectors.npy"),
            "past": pd.read_csv(ROOT / "models/incident_index.csv")}


def top_k(model, text, k):
    """The k most likely labels with their probabilities."""
    proba = model.predict_proba([text])[0]
    order = np.argsort(proba)[::-1][:k]
    return [(model.classes_[i], float(proba[i])) for i in order]


st.set_page_config(page_title="Incident Triage Assistant", layout="wide")
st.title("Incident Triage Assistant")
st.caption("Suggestions only. The analyst makes the final decision.")
m = load_models()

short = st.text_input("Short description")
details = st.text_area("Description (optional)")

if st.button("Analyse ticket") and short.strip():
    text = clean_text(short + " " + details)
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
    st.dataframe(similar)

# Batch mode: classify a whole CSV of tickets at once
st.divider()
st.subheader("Batch mode")
file = st.file_uploader("Upload a CSV with a 'short_description' column", type="csv")
if file:
    df = pd.read_csv(file)
    texts = df["short_description"].astype(str).apply(clean_text)
    df["pred_category"] = m["category"].predict(texts)
    df["pred_priority"] = m["priority"].predict(texts)
    df["pred_team"] = m["team"].predict(texts)
    st.dataframe(df)
    st.download_button("Download predictions", df.to_csv(index=False), "predictions.csv")
```

Start it with `streamlit run app/app.py`. The browser opens at `http://localhost:8501`.

**What each part does:**

- **`load_models`** loads the three saved models and the search index. `@st.cache_resource` keeps them in memory, so the app answers quickly after the first load.
- **`top_k`** asks a model for the probability of every label and returns the highest ones. The probability is the **confidence score**.
- **The input boxes and button** are the form the analyst fills in. Pressing *Analyse ticket* cleans the text exactly as in training, then runs the three models and the similarity search.
- **`THRESHOLD`** turns the human-in-the-loop idea into code: if any confidence is below 60%, a yellow "manual review" warning appears. P1/P2 predictions show a red banner. The 60% is tuned in Week 11.
- **Batch mode** lets a user upload many tickets in a CSV and download all predictions at once, which is useful for the evaluation and the demo.

**Tested example** (helper code run against the trained demo models): the ticket *"urgent: nightly payroll export job failed in HR app for multiple users"* came back as **Batch Job Failure** (84%), **P1** (93%), and **App Support L2** (92%). That's exactly how an experienced analyst would triage it.

**Using DistilBERT instead:** if DistilBERT wins in Step 8, load it with Hugging Face's `pipeline`. Replace the category model with:

```python
from transformers import pipeline
clf = pipeline("text-classification", model=str(ROOT / "models/distilbert_category"))
result = clf(text)[0]            # e.g. {'label': 'Database Error', 'score': 0.91}
category, cat_conf = result["label"], result["score"]
```

## Step 10 – Running, sharing and the demo

**Run everything in order** (from the project folder, with the virtual environment active):

```bash
python src/generate_synthetic.py     # Step 3: create 5,000 synthetic incidents
python src/split.py                  # Step 4: clean + train/test/unseen files
python src/train_baselines.py        # Step 5: train and save baseline models
#   Step 6: run notebooks/03_distilbert_colab.ipynb in Google Colab
python src/build_index.py            # Step 7: build similar-incident index
python src/evaluate.py               # Step 8: reports and confusion matrix
streamlit run app/app.py             # Step 9: open the analyst app
```

Because every script uses a fixed random seed, anyone (including the examiner) who runs these commands gets the same dataset and very similar results.

**Saving to GitHub**

```bash
git add .
git commit -m "Week 5: baseline models and results"
git push
```

Commit at least once a week with a clear message. The history then shows steady progress that matches the weekly updates.

Add a `.gitignore` file so large or private files aren't uploaded:

```
.venv/
checkpoints/
models/distilbert_*/
```

GitHub blocks files over 100 MB, and a fine-tuned DistilBERT model is a few hundred MB. Keep it in Google Drive, or upload it free to the Hugging Face Hub, and say where it lives in the README.

**README.md should contain:** a one-paragraph project summary, the folder structure, the setup commands (Step 1), the run order above, where the datasets come from with their licences, and a screenshot of the app.

**Sharing a live demo (optional):** on share.streamlit.io, sign in with GitHub, pick the repository, and set the main file to `app/app.py`. Streamlit Community Cloud installs `requirements.txt` and gives a public link. The free tier has limited memory, so start with the baseline models; if the cloud app is slow or fails to start, run the demo from the laptop instead.

**Demo video for the viva (Week 12, 3–5 minutes):**

1. Open the app.
2. Enter a clear ticket, e.g. a batch job failure, and show the category, priority, teams and similar fixes.
3. Enter a vague ticket, e.g. "not working pls help", and show the low-confidence warning.
4. Show batch mode with a small CSV.
5. End on the results table from Step 8.

## Which step happens in which week

This ties the guide to the 12-week plan and the weekly updates.

| Week | Steps in this guide | Files produced |
| --- | --- | --- |
| 1–2 | Requirements and design; Step 1 (setup) | `requirements.txt`, GitHub repo, design notes |
| 3 | Step 2 (public data); start Step 3 | `src/download_data.py`, `notebooks/01_explore_data.ipynb`, first synthetic batch |
| 4 | Finish Step 3; Step 4 (clean and split) | `src/generate_synthetic.py`, `src/clean.py`, `src/split.py`, `data/processed/*.csv` |
| 5–6 | Step 5 (baselines) | `src/train_baselines.py`, `models/*_lr.joblib`, results tables |
| 7–8 | Step 6 (DistilBERT on Colab) | `notebooks/03_distilbert_colab.ipynb`, `models/distilbert_*` (in Google Drive) |
| 9 | Step 7 (similar-incident search) | `src/build_index.py`, `models/incident_vectors.npy`, `models/incident_index.csv` |
| 10 | Step 9 (Streamlit app) | `app/app.py`, screenshots |
| 11 | Step 8 (evaluation) | `src/evaluate.py`, `reports/*.png`, Precision@5 sheet |
| 12 | Step 10 (README, demo, report) | `README.md`, demo video, final report |
