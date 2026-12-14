"""Clean the synthetic data and create train / test / unseen-scenario test sets."""
import pathlib

import pandas as pd
from sklearn.model_selection import train_test_split

from clean import clean_text

ROOT = pathlib.Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "data/synthetic/synthetic_incidents.csv")
df["text"] = df["short_description"].apply(clean_text)
before = len(df)
df = df.drop_duplicates(subset=["text", "category", "priority", "assignment_group"])
print(f"kept {len(df):,} of {before:,} tickets after removing exact duplicates")

# 1) Hold out one whole scenario per category (all its wordings): problems the model never sees.
#    scenario_id is zero-padded ("Category#08"), so "max" really is the last scenario.
last_scenario = df.groupby("category")["scenario_id"].transform("max")
unseen = df[df["scenario_id"] == last_scenario]
rest = df[df["scenario_id"] != last_scenario]

# 2) Normal 80/20 split of the rest, keeping each category's share equal
train, test = train_test_split(rest, test_size=0.2, stratify=rest["category"], random_state=42)

out = ROOT / "data/processed"
for name, part in [("train", train), ("test", test), ("test_unseen", unseen)]:
    part.to_csv(out / f"{name}.csv", index=False)
    print(f"{name:12s} {len(part):,}")
