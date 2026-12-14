# AI Incident Ticket Classification – Incident Triage Assistant

An assistant for application-support analysts. For a new incident ticket it will suggest the **category**, the **priority** (P1–P4) and the **top 3 assignment groups**, each with a confidence score, and show the **5 most similar past incidents** with their fixes. When confidence is low it flags the ticket for manual review. The analyst always makes the final decision.

It is trained on a labelled **synthetic** application-support dataset whose rules come from a real ServiceNow log (UCI). It is tested on held-out synthetic scenarios and on **real** IT tickets (Zenodo). No company data is used. All tools are free.

The full step-by-step design is in [Implementation Guide – AI Incident Ticket Classification.md](Implementation%20Guide%20–%20AI%20Incident%20Ticket%20Classification.md).

## Progress: Weeks 1–4

| Week | Work | Files |
| --- | --- | --- |
| 1–2 | Requirements, design, environment setup | `requirements.txt`, design guides |
| 3 | Public data downloaded; real UCI patterns studied | `src/download_data.py`, `src/explore_uci.py`, `reports/uci_stats.txt` |
| 3–4 | Synthetic dataset generated | `src/generate_synthetic.py`, `data/synthetic/synthetic_incidents.csv` |
| 4 | Text cleaned, PII masked, data split | `src/clean.py`, `src/split.py`, `data/processed/*.csv` |

## Folder structure

```
ml-incident-identifier/
├── data/
│   ├── raw/{uci,hf,zenodo}/   # public datasets exactly as downloaded
│   ├── synthetic/             # generated incidents
│   └── processed/             # cleaned train / test / test_unseen splits
├── notebooks/01_weeks1-4_colab.ipynb   # Weeks 1–4 on Google Colab
├── src/
│   ├── download_data.py       # Step 2  – UCI, Hugging Face, Zenodo
│   ├── explore_uci.py         # Step 2a – real priority/routing patterns
│   ├── generate_synthetic.py  # Step 3  – 7 categories × 9 scenarios × 4 wordings
│   ├── clean.py               # Step 4a – lowercase + PII masking
│   └── split.py               # Step 4b – train / test / unseen-scenario test
├── reports/                   # results and statistics
└── requirements.txt
```

## Setup

Python 3.10+ (tested with 3.12). From the project folder:

```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Or run everything on Google Colab with [notebooks/01_weeks1-4_colab.ipynb](notebooks/01_weeks1-4_colab.ipynb): upload the project folder to Google Drive as `MyDrive/ml-incident-identifier`, open the notebook in Colab and choose **Runtime → Run all**.

## Run order

```bash
python src/download_data.py        # Step 2: public datasets
python src/explore_uci.py          # Step 2a: UCI statistics -> reports/uci_stats.txt
python src/generate_synthetic.py   # Step 3: 8,000 synthetic incidents
python src/split.py                # Step 4: clean + train/test/unseen files
```

Every script uses a fixed seed (42), so the same commands give the same dataset.

## Datasets

| Dataset | Use | Licence |
| --- | --- | --- |
| [UCI Incident management process enriched event log](https://archive.ics.uci.edu/dataset/498) – 24,918 ServiceNow incidents | Real priority / routing patterns that shaped the generator | UCI terms; cite the dataset |
| [Zenodo – Classification of IT Support Tickets](https://doi.org/10.5281/zenodo.7648117) – real tickets, 7 categories | **Real-world test only**, never used for training | CC BY 4.0 |
| [Hugging Face Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) – 17,893 English IT tickets kept | Downloaded and explored; its queues don't map onto our labels, so it is not merged into training | CC BY-NC 4.0 (non-commercial) |

**UCI findings** (`reports/uci_stats.txt`): impact × urgency gives priority exactly as the ITIL matrix says. That matrix is the `PRIORITY` table in the generator. Real P1 share is 1.1%, and 45.6% of incidents were reassigned at least once. The synthetic data uses P1 ≈ 8.5% so the models will see enough critical examples.

## Data splits (Step 4)

8,000 synthetic incidents → 7,927 after removing exact duplicates, split into:
- **train** and **test** (80/20, stratified by category): seen scenarios, new tickets.
- **test_unseen**: one whole scenario per category held out, to test problems the model has never seen.

## Notes

- The Zenodo record also contains the original authors' model files (`.h5`, `.pickle`, `code.py`). They are not used or loaded by this project.
