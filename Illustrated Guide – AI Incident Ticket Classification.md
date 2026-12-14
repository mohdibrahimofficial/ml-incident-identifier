# Illustrated Guide – AI Incident Ticket Classification

A picture-first walk through the project, written for readers who don't write code. Each step has a picture, a plain-language explanation, and short **Technical term** notes for readers who want the exact wording. Every number in this guide comes from the actual run of the project. The full technical guide, with all the code, is [Implementation Guide – AI Incident Ticket Classification.md](Implementation%20Guide%20–%20AI%20Incident%20Ticket%20Classification.md).

## What the project does

When an application-support ticket arrives, an analyst has to decide **what kind of problem** it is, **how urgent** it is, **which team** should fix it, and whether **something similar has been fixed before**. This project builds an assistant that suggests all four in a second, with a confidence score for each. The analyst still makes the final decision.

![The whole system on one page](docs/images/00-overview.svg)

Read the picture from left to right:

1. **Data:** a real incident log teaches us the rules, our own generator creates labelled practice tickets, and real tickets from another source are kept aside as the final exam.
2. **Prepare:** the text is tidied, personal details are hidden, and the tickets are divided into "learn from" and "test on" piles.
3. **Models:** three models predict category, priority and team, and a search finds similar past incidents.
4. **Analyst:** everything appears on one screen, and the analyst decides.

---

## Step 1 – Setting up the tools

![Where each part runs](docs/images/01-setup.svg)

Everything uses free tools:

- **Laptop:** most of the work runs here, in Python.
- **Google Colab:** a free graphics card (GPU) in the browser, for training the larger language model.
- **GitHub:** keeps every version of the code.
- **Streamlit:** turns the finished Python program into a web page.

This laptop also has its own NVIDIA graphics card, so the larger model was trained locally as well. The Colab version is ready for anyone without one.

> **Technical term – virtual environment:** a private "box" of Python libraries just for this project, so it can't clash with anything else on the computer.

---

## Step 2 – Getting the public data

![Three public datasets](docs/images/02-data.svg)

No company data is used. Three free public datasets each have their own job:

| Dataset | What it is | Its job |
| --- | --- | --- |
| **UCI incident log** | 24,918 real ServiceNow incidents. The ticket text was removed, but impact, urgency, priority and team remain. | Teaches us how real priority and routing work |
| **Hugging Face tickets** | 61,765 customer-support tickets, of which 17,893 are English IT tickets | Explored only: its team names don't match ours, so it isn't used for training |
| **Zenodo tickets** | 2,229 real IT tickets written by real users | The final real-world exam, never used for training |

### What the real incidents taught us

![What the UCI incidents taught us](docs/images/02-uci-findings.svg)

- **Priority follows a fixed rule.** Every real incident follows the ITIL table: high impact plus high urgency gives P1, and so on. The same table is built into our generator.
- **Critical incidents are rare:** only 1.1% of real incidents are P1. Our practice data keeps P1 rare too, at 8.5%, so the models still see enough examples to learn from.
- **Tickets often bounce between teams:** 45.6% of real incidents were reassigned at least once.

> **Technical terms – impact and urgency:** *Impact* is how many people or how much of the business is affected. *Urgency* is how quickly it must be fixed. ITIL is the standard IT service-management framework that combines the two into a priority, P1 (critical) to P4 (low).

---

## Step 3 – Creating the practice tickets (synthetic data)

Real company tickets can't be used, so a program writes realistic support tickets. Each one already carries the right answers (its labels).

![How one synthetic ticket is built](docs/images/03-synthetic.svg)

Every ticket is built in four layers:

1. **Scenario:** a real kind of support problem, such as "nightly batch job aborted", with its usual team, how serious it normally is, and the fix that solved it.
2. **Template:** one of four different wordings of that problem, with blanks such as *{app}* and *{job}* filled in at random.
3. **Variation:** informal starts and endings ("URGENT -", "pls help", "for all users in Pune") and the occasional typo, so the tickets read like real, rushed users wrote them.
4. **Labels:** the priority is worked out from clues in the text, as an analyst would judge it. "All users" or "multiple users" raises the impact, and "urgent" raises the urgency. The ITIL table then gives P1–P4. In 10% of tickets the impact is changed at random, because real analysts don't always agree.

The result is **7 categories × 9 scenarios × 4 wordings = 252 different wordings**, which produce **8,000 labelled tickets**.

The seven categories are Login/Access, Batch Job Failure, Performance/Slowness, Database Error, Integration/API Error, Application Error and Data Issue. The five teams are App Support L1, App Support L2, Database Team, Middleware/Integration Team and Infrastructure Team.

> **Why so many wordings?** The technical guide's first test used only 3 wordings per category. The models then scored 100% on familiar wordings but only about 17% on a new one: they had learnt the sentences by heart instead of their meaning. With 252 wordings, the score on brand-new problem types rose to about 58% (see Step 8).

> **Technical term – random seed (42):** a fixed starting point for the "random" choices, so anyone who runs the generator gets exactly the same 8,000 tickets.

---

## Step 4 – Cleaning, hiding personal details and splitting

### 4a. Cleaning and masking

![Cleaning and masking example](docs/images/04-clean.svg)

Before any learning, every ticket is tidied:

- Everything is made lowercase, so "LOGIN" and "login" count as the same word.
- Emails, IP addresses and phone numbers are replaced with tags such as **[EMAIL]**, so no personal details reach the models.
- Extra spaces are removed.

The app uses exactly the same cleaning, so new tickets are treated the same way as the training tickets.

### 4b. Splitting the tickets

![Splitting into train, test and unseen](docs/images/04-split.svg)

1. **Exact duplicates are removed:** 7,927 of the 8,000 tickets remain.
2. **One whole scenario per category is held back** (all four of its wordings). These 883 tickets form the **unseen** test, a kind of problem the models never see while learning.
3. **The rest is split 80 / 20:** 5,635 tickets to learn from (**train**) and 1,409 for a normal check (**test**). Each pile keeps the same mix of categories.

> **Technical term – stratified split:** each category keeps the same share in both the train and the test pile, so neither pile is lopsided.

---

## Step 5 – Baseline models (the simple, fast ones)

Baselines are quick, simple models that set the score to beat. They train in seconds on a normal laptop.

![Baseline models](docs/images/05-baselines.svg)

Each model works in two parts:

1. **Word scores (TF-IDF):** every word and two-word phrase gets a score. It scores high when it is frequent in this ticket but rare in other tickets. "nightly payroll" scores 0.36, while a common word like "in" scores only 0.08.
2. **Classifier:** learns which word-score patterns go with which answer. Four types were compared for category. **Logistic Regression** is kept for the app, because it gives a probability for every possible answer, and that probability becomes the confidence score.

Three separate models are trained:

- **Category:** which kind of problem.
- **Priority:** P1–P4, trained so that mistakes on rare P1 tickets **cost more** (class weights).
- **Team:** the **3 most likely teams** are suggested, not just one.

> **Technical terms:** *TF-IDF* stands for "term frequency – inverse document frequency" (the word scores). *Class weights* make the model pay more attention to rare classes such as P1. *Cross-validation* (used when comparing the four classifiers) trains and tests 5 times on different slices of the training data, for a fairer score.

---

## Step 6 – DistilBERT (the language model)

![DistilBERT fine-tuning](docs/images/06-distilbert.svg)

DistilBERT is a ready-made model that has already read a huge amount of English and understands words in context. **Fine-tuning** gives it a short extra course on our tickets:

- Each answer gets a number, because the model works with numbers.
- Ticket text is split into word pieces the model knows.
- It reads the training tickets up to 4 times, in small steps, so it keeps its general English.
- 10% of the training tickets are kept aside as a **mini-exam** after every pass. The best version is kept, and training stops early once the score stops improving. This prevents memorising.

Two DistilBERT models were trained, one for category and one for priority (the priority model uses class weights, as in Step 5). On the laptop's graphics card the category model trained in about 41 seconds. Each saved model is about 250 MB, too big for GitHub, so they are kept separately.

> **Technical terms:** *Epoch* is one full pass through the training data. *Validation set* is the 10% mini-exam. *Overfitting* is when a model memorises the training examples instead of learning the pattern.

---

## Step 7 – Similar-incident search

This works like the team's memory: for a new ticket, it finds the 5 past incidents that **mean** the same thing and shows how each was fixed.

![Similar-incident search](docs/images/07-similar.svg)

- Every ticket is turned into **384 numbers** that capture its meaning, using a small free model called *all-MiniLM-L6-v2*. Tickets with similar meaning get similar numbers, so they sit close together.
- All 5,635 past tickets are converted once and saved, so each search is instant.
- For a new ticket, the 5 closest past tickets are returned with their fixes and a **similarity score** (closer to 1 means more similar).

In the real result above, the new ticket says "cannot **sign in** … password **rejected**", and the closest past ticket says "login failing … **invalid** user/password". The words differ but the meaning matches, which plain keyword search would miss.

> **Technical terms:** *Sentence embedding* is the list of 384 numbers. *Cosine similarity* is the score that measures how close two embeddings are.

---

## Step 8 – Evaluation (how good is it?)

![Four tests, from easy to hard](docs/images/08-tests.svg)

The models are tested four ways, each harder than the last:

1. **Normal test:** new tickets from familiar scenarios.
2. **Unseen scenarios:** a type of problem never seen during learning. This tests understanding, not memory.
3. **Real tickets (Zenodo):** written by real users. Only categories that clearly match ours are used: *Active Directory* and *Fileservice* map to Login/Access, and *Software* maps to Application Error. That gives 1,039 of the 2,229 tickets.
4. **Human check:** for about 50 real tickets, a person marks each of the 5 suggested past fixes as useful or not, in a spreadsheet. This one is done by hand in Week 11.

### Category results

![Category results per model](docs/images/08-results-category.svg)

| Model | Normal test | Unseen scenarios | Real Zenodo tickets |
| --- | --- | --- | --- |
| Logistic Regression (used in the app) | 1.00 | 0.58 | 0.55 |
| Linear SVM | 1.00 | 0.59 | – |
| Naive Bayes | 1.00 | 0.58 | – |
| Random Forest | 1.00 | 0.53 | – |
| DistilBERT | 1.00 | 0.56 | – |

- Every model scores about 1.0 on the normal test, but that only shows the wording is learnable.
- **The unseen and real-ticket scores are the honest measures**, and the final model is chosen on those.
- On real tickets, Login/Access transfers well (score 0.88). Application Error does not (only 13% found), because real "Software" tickets are mostly installs and updates, which our scenarios don't cover.

> **Technical term – macro F1:** one score from 0 to 1 that balances "how many of its answers were right" (precision) against "how many of the right answers it found" (recall), averaged equally over all categories. 1.0 is perfect.

### Which categories get mixed up

This chart is the confusion matrix from the unseen-scenario test. Each row is the true category and each column is the model's answer, so dark squares on the diagonal mean correct answers.

![Confusion matrix on unseen scenarios](reports/confusion_category_unseen.png)

For example, 82 of the 114 unseen Database Error tickets were answered as Batch Job Failure. The held-back database scenario is "database backup failed", and a failed backup reads very much like a failed job.

### Priority, team and similar-incident results

![Priority, team and similar-incident results](docs/images/08-results-more.svg)

| What was measured | Result |
| --- | --- |
| P1 tickets caught, without class weights | 0.30 (about 3 in 10) |
| P1 tickets caught, **with class weights** | **0.72** (about 7 in 10), overall score unchanged (0.550 → 0.553) |
| Priority, DistilBERT with class weights (macro F1) | 0.68 normal test, 0.48 unseen |
| Right team as first choice | 0.94 normal test, 0.64 unseen |
| Right team **in the top 3** | 1.00 normal test, **0.96** unseen |
| Similar search: of 5 suggestions, share with the same fix (normal test) | 0.86 |
| Similar search: of 5 suggestions, share with the same category (unseen) | 0.54 |

> **Technical terms:** *Recall* is the share of real P1 tickets the model catches. *Top-3 accuracy* is how often the right team is among the 3 suggestions. *Precision@5 (P@5)* is how many of the 5 suggested past incidents are relevant.

---

## Step 9 – The analyst app

![The analyst screen](docs/images/09-app.svg)

The analyst types a ticket and presses **Analyse ticket**. The screen then shows:

- **Category, priority and best team**, each with a confidence score.
- A **red banner** for P1 or P2: follow the major-incident process.
- A **yellow "manual review" warning** whenever any confidence is below 60%. For example, the vague ticket "not working pls help" gets this warning.
- The **top 3 teams** and the **5 most similar past incidents** with their fixes.
- **Batch mode:** upload a whole CSV file of tickets, then download every prediction with a "needs review" flag.
- A sidebar switch to use **DistilBERT** for the category instead of the baseline model.

The tested example *"urgent: nightly payroll export job failed in HR app for multiple users"* came back as **Batch Job Failure (84%)**, **P1 (77%)** and **App Support L2 (93%)**, the same triage an experienced analyst would give.

---

## Step 10 – Running, saving and sharing

![Running everything in order](docs/images/10-run.svg)

- The scripts run in order, from downloading the data to opening the app. Because every random choice uses a fixed seed, anyone (including the examiner) who runs them gets the same data and near-identical results.
- **GitHub** stores the code, with at least one commit a week, so the history matches the weekly updates.
- The large DistilBERT models stay in Google Drive or on the Hugging Face Hub.
- A **live link** can optionally be shared through Streamlit Community Cloud.
- The **demo video** (3–5 minutes) shows a clear ticket, a vague ticket, batch mode, and the results table.

---

## Which step happens in which week

| Week | Steps | What is produced |
| --- | --- | --- |
| 1–2 | Requirements and design; Step 1 (setup) | Tool setup, GitHub repository, design notes |
| 3 | Step 2 (public data); start Step 3 | Downloaded datasets, UCI findings, first synthetic batch |
| 4 | Finish Step 3; Step 4 (clean and split) | Full synthetic dataset, train / test / unseen files |
| 5–6 | Step 5 (baselines) | Baseline models and first results tables |
| 7–8 | Step 6 (DistilBERT) | Fine-tuned DistilBERT models |
| 9 | Step 7 (similar-incident search) | Search index of past incidents |
| 10 | Step 9 (analyst app) | Working app and screenshots |
| 11 | Step 8 (evaluation) | Results tables, charts, human-check spreadsheet |
| 12 | Step 10 (README, demo, report) | README, demo video, final report |
