I've built the whole project from your guide in this folder and run every step end to end. The analyst app is running now at http://localhost:8501.

**Built:**
- All the scripts in [src/](src/) (download, explore, generate, clean, split, baselines, DistilBERT, similarity index, evaluation), plus [app/app.py](app/app.py), [notebooks/03_distilbert_colab.ipynb](notebooks/03_distilbert_colab.ipynb), [requirements.txt](requirements.txt), [.gitignore](.gitignore) and [README.md](README.md), which holds the results table.
- **Synthetic data:** 252 wordings (7 categories × 9 scenarios × 4 wordings) instead of the guide's 21. That gave 8,000 incidents, of which 7,927 were left after removing duplicates; P1 is about 8.5%.
- **Unseen test:** instead of holding back one wording per category, I hold back a whole scenario (all its wordings), which is a stricter test.
- **GPU:** your RTX 3050 works with PyTorch 2.14.1+cu126, and DistilBERT trains in about a minute.

**Main results** (macro F1 for category and priority):

| | Normal test | Unseen scenarios | Real Zenodo tickets |
|---|---|---|---|
| TF-IDF + LR, category | 1.00 | **0.58** (guide demo got 0.17) | 0.55 |
| DistilBERT, category | 1.00 | 0.56 | – |
| DistilBERT (weighted), priority | 0.68 | 0.48 | – |
| LR (balanced), priority | 0.55, P1 recall 0.72 (0.30 without weights) | 0.42 | – |
| Team, top-3 accuracy | 0.999 | 0.958 | – |

The app test with your guide's example ticket matched it: Batch Job Failure (84%), P1 with the major-incident banner, and App Support L2. "not working pls help" correctly got the low-confidence warning.

**Worth knowing:**
- **Zenodo is general workplace IT** (Office 365, file shares, printers) and partly in German, Portuguese and Spanish, so only 3 of its 7 categories map onto ours. I mapped Active Directory and Fileservice to Login/Access, and Software to Application Error, which covers 1,039 tickets. Login/Access carries over well to real tickets (F1 0.88), but Application Error doesn't (recall 0.13), because real "Software" tickets are mostly installs and updates. Please check this mapping: it's `ZENODO_MAP` in [src/evaluate.py](src/evaluate.py).
- **The Hugging Face dataset** downloaded fine (17,893 English IT tickets), but its queues don't match our categories, so it isn't used for training. That differs from the guide, which planned to use it as extra training data for priority and team.
- **The Zenodo record** also included the original authors' model files (`.h5`, `.pickle`, `code.py`). I didn't load or run them; they just sit in `data/raw/zenodo/`.
- **Real vs synthetic P1:** UCI confirms the ITIL impact × urgency table exactly, but real P1 is only 1.1%, against 8.5% in our data. The README says why.
- **Not done, as agreed:** no git repository and no exploration notebooks 01, 02 and 04.