# AI Incident Ticket Classification – Incident Triage Assistant

An assistant for application-support analysts. For a new incident ticket it suggests the **category**, the **priority** (P1–P4) and the **top 3 assignment groups**, each with a confidence score, and shows the **5 most similar past incidents** with their fixes. When confidence is low it flags the ticket for manual review. The analyst always makes the final decision.

It is trained on a labelled **synthetic** application-support dataset whose rules come from a real ServiceNow log (UCI). It is tested on held-out synthetic scenarios and on **real** IT tickets (Zenodo). No company data is used. All tools are free: Python, scikit-learn, Hugging Face, Sentence-BERT and Streamlit.

The full step-by-step design is in [Implementation Guide – AI Incident Ticket Classification.md](Implementation%20Guide%20–%20AI%20Incident%20Ticket%20Classification.md).

## Folder structure

```
ml-incident-identifier/
├── data/
│   ├── raw/{uci,hf,zenodo}/   # public datasets exactly as downloaded
│   ├── synthetic/             # generated incidents
│   └── processed/             # cleaned train / test / test_unseen splits
├── notebooks/03_distilbert_colab.ipynb   # DistilBERT on Google Colab
├── src/
│   ├── download_data.py       # Step 2  – UCI, Hugging Face, Zenodo
│   ├── explore_uci.py         # Step 2a – real priority/routing patterns
│   ├── generate_synthetic.py  # Step 3  – 7 categories × 9 scenarios × 4 wordings
│   ├── clean.py               # Step 4a – lowercase + PII masking
│   ├── split.py               # Step 4b – train / test / unseen-scenario test
│   ├── train_baselines.py     # Step 5  – TF-IDF + LR / SVM / NB / RF
│   ├── train_distilbert.py    # Step 6  – DistilBERT on a local GPU
│   ├── build_index.py         # Step 7  – Sentence-BERT similar-incident index
│   └── evaluate.py            # Step 8  – reports, confusion matrix, P@5, Zenodo
├── models/                    # saved models and search index
├── reports/                   # results tables and charts
├── app/app.py                 # Step 9  – Streamlit analyst screen
└── requirements.txt
```

## Setup

Python 3.10+ (tested with 3.12). From the project folder:

```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
# Optional, for an NVIDIA GPU: install the CUDA build of PyTorch first
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Without a GPU, use the plain `pip install -r requirements.txt`. DistilBERT can then be trained on Google Colab with [notebooks/03_distilbert_colab.ipynb](notebooks/03_distilbert_colab.ipynb).

## Run order

```bash
python src/download_data.py                        # Step 2: public datasets
python src/explore_uci.py                          # Step 2a: UCI statistics -> reports/uci_stats.txt
python src/generate_synthetic.py                   # Step 3: 8,000 synthetic incidents
python src/split.py                                # Step 4: clean + train/test/unseen files
python src/train_baselines.py                      # Step 5: baseline models -> models/*_lr.joblib
python src/train_distilbert.py --label category    # Step 6 (GPU, ~1 min on an RTX 3050)
python src/train_distilbert.py --label priority --weighted
python src/build_index.py                          # Step 7: similar-incident index
python src/evaluate.py                             # Step 8: reports/evaluation.txt, results_summary.csv
streamlit run app/app.py                           # Step 9: http://localhost:8501
```

Every script uses a fixed seed (42), so the same commands give the same dataset and near-identical results.

## Datasets

| Dataset | Use | Licence |
| --- | --- | --- |
| [UCI Incident management process enriched event log](https://archive.ics.uci.edu/dataset/498) – 24,918 ServiceNow incidents | Real priority / routing patterns that shaped the generator | UCI terms; cite the dataset |
| [Zenodo – Classification of IT Support Tickets](https://doi.org/10.5281/zenodo.7648117) – 2,229 real tickets, 7 categories | **Real-world test only**, never used for training | CC BY 4.0 |
| [Hugging Face Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) – 17,893 English IT tickets kept | Downloaded and explored; its queues don't map onto our labels, so it is not merged into training | CC BY-NC 4.0 (non-commercial) |

**UCI findings** (`reports/uci_stats.txt`): impact × urgency gives priority exactly as the ITIL matrix says. That matrix is the `PRIORITY` table in the generator. Real P1 share is 1.1%, and 45.6% of incidents were reassigned at least once. The synthetic data uses P1 ≈ 8.5% so the models see enough critical examples, and class weighting handles the remaining imbalance.

## Results (first full run)

Test sets: **normal** = seen scenarios, new tickets (1,409); **unseen** = one whole scenario per category held out (883); **Zenodo** = real tickets in the categories that clearly match ours (Active Directory and Fileservice → Login/Access, Software → Application Error; 1,039 tickets).

| Model | Task | Normal | Unseen | Zenodo |
| --- | --- | --- | --- | --- |
| TF-IDF + Logistic Regression | category, macro F1 | 1.000 | 0.581 | 0.550 |
| TF-IDF + Linear SVM | category, macro F1 | 1.000 | 0.593 | – |
| TF-IDF + Naive Bayes | category, macro F1 | 1.000 | 0.582 | – |
| TF-IDF + Random Forest | category, macro F1 | 0.998 | 0.531 | – |
| DistilBERT | category, macro F1 | 0.999 | 0.562 | – |
| TF-IDF + LR (balanced) | priority, macro F1 / P1 recall | 0.553 / 0.721 | 0.423 / 0.667 | – |
| DistilBERT (weighted) | priority, macro F1 | 0.677 | 0.483 | – |
| TF-IDF + LR | team, top-1 / top-3 accuracy | 0.937 / 0.999 | 0.643 / 0.958 | – |
| Sentence-BERT | similar incidents, Precision@5 (same fix) | 0.858 | – * | – |
| Sentence-BERT | similar incidents, Precision@5 (same category) | – | 0.539 | – |

\* An unseen scenario's fix never appears in the index, so "same fix" is 0 by design. "Same category" is the fair measure there.

Takeaways:
- Seen-scenario scores of about 1.0 only show the wording is learnable. The **unseen and Zenodo** scores are the honest measures, and they are what model choice should be based on.
- Class weights raised P1 recall from 0.30 to 0.72 for no loss in macro F1.
- On real tickets, Login/Access transfers well (F1 0.88), but Application Error does not (recall 0.13): real "Software" tickets are mostly installs and updates, which our scenarios don't cover. More scenarios is the main lever for improvement.

## The app

`streamlit run app/app.py`: type a ticket, get category, priority and top-3 teams with confidences, a low-confidence warning (threshold 60%), a red banner for P1/P2, and the 5 most similar past fixes. If `models/distilbert_category/` exists, a sidebar toggle switches category prediction to DistilBERT. **Batch mode** classifies an uploaded CSV with a `short_description` column and offers the predictions for download.

Example: *"urgent: nightly payroll export job failed in HR app for multiple users"* → Batch Job Failure (84%), P1 (77%), App Support L2 (93%).

## Notes

- Fine-tuned DistilBERT models (`models/distilbert_*`, ~250 MB each) are git-ignored, because GitHub blocks files over 100 MB. Keep them in Google Drive or on the Hugging Face Hub.
- The Zenodo record also contains the original authors' model files (`.h5`, `.pickle`, `code.py`). They are not used or loaded by this project.
