"""Step 2 - Download the three public datasets into data/raw/.

    python src/download_data.py            # all datasets
    python src/download_data.py uci hf     # only some of them
"""
import io
import json
import pathlib
import sys
import urllib.request
import zipfile

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

UCI_ZIP = ("https://archive.ics.uci.edu/static/public/498/"
           "incident+management+process+enriched+event+log.zip")
ZENODO_RECORD = "7648117"
HF_NAME = "Tobi-Bueck/customer-support-tickets"
IT_QUEUES = ["Technical Support", "IT Support", "Product Support",
             "Service Outages and Maintenance"]


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "incident-triage-student-project"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


# ---------------------------------------------------------------- 2a. UCI
def download_uci():
    out = RAW / "uci" / "incident_event_log.csv"
    if out.exists():
        print("UCI: already downloaded ->", out)
    else:
        try:
            from ucimlrepo import fetch_ucirepo
            log = fetch_ucirepo(id=498).data.original      # 498 = this dataset's UCI number
        except Exception as e:                              # older UCI sets are not always importable
            print(f"UCI: ucimlrepo failed ({e.__class__.__name__}); downloading the zip instead")
            with zipfile.ZipFile(io.BytesIO(fetch(UCI_ZIP))) as zf:
                name = next(n for n in zf.namelist() if n.endswith(".csv"))
                log = pd.read_csv(zf.open(name))
        log.to_csv(out, index=False)
        print("UCI: saved", out)

    log = pd.read_csv(out, low_memory=False)
    incidents = log.sort_values(["number", "sys_mod_count"]).drop_duplicates("number", keep="last")
    print(f"UCI: {len(log):,} event rows, {len(incidents):,} incidents")


# ---------------------------------------------------------------- 2b. Hugging Face
def download_hf():
    from datasets import load_dataset

    hf = load_dataset(HF_NAME, split="train").to_pandas()
    print("HF: columns", list(hf.columns), f"({len(hf):,} rows)")
    hf = hf[hf["language"] == "en"]                           # English only
    hf = hf[hf["queue"].isin(IT_QUEUES)]                      # IT-related tickets only
    hf["text"] = hf["subject"].fillna("") + ". " + hf["body"].fillna("")
    out = RAW / "hf" / "hf_it_tickets.csv"
    hf[["text", "queue", "priority"]].to_csv(out, index=False)
    print(f"HF: {len(hf):,} English IT tickets kept -> {out}")


# ---------------------------------------------------------------- 2c. Zenodo
def download_zenodo():
    folder = RAW / "zenodo"
    try:
        meta = json.loads(fetch(f"https://zenodo.org/api/records/{ZENODO_RECORD}"))
        files = meta.get("files", [])
        for f in files:
            name = f["key"]
            url = f["links"]["self"]
            target = folder / name
            if not target.exists():
                target.write_bytes(fetch(url))
            print("Zenodo: saved", target)
            if name.lower().endswith(".zip"):
                with zipfile.ZipFile(target) as zf:
                    zf.extractall(folder)
                print("Zenodo: extracted", name)
    except Exception as e:
        print(f"Zenodo: automatic download failed ({e}).")
        print("  Download the CSV manually from https://doi.org/10.5281/zenodo.7648117 "
              f"into {folder}")
        return

    for csv in folder.glob("**/*.csv"):
        z = pd.read_csv(csv)
        print(f"\nZenodo file {csv.name}: {len(z):,} rows, columns {list(z.columns)}")
        print(z.head(3).to_string())


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["uci", "hf", "zenodo"]
    for key, func in [("uci", download_uci), ("hf", download_hf), ("zenodo", download_zenodo)]:
        if key in wanted:
            try:
                func()
            except Exception as e:                                # keep going with the others
                print(f"{key}: FAILED - {e!r}")
            print()
