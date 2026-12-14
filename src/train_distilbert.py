"""Step 6 (local version) - fine-tune DistilBERT on this laptop's GPU.

Same code as notebooks/03_distilbert_colab.ipynb, but paths point at the project folder.

    python src/train_distilbert.py --label category
    python src/train_distilbert.py --label priority --weighted
    python src/train_distilbert.py --label assignment_group
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback,
                          Trainer, TrainingArguments)

ROOT = pathlib.Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--label", default="category", choices=["category", "priority", "assignment_group"])
parser.add_argument("--weighted", action="store_true", help="class weights so rare labels count more")
parser.add_argument("--epochs", type=int, default=4)
args_cli = parser.parse_args()
LABEL = args_cli.label

print("GPU available:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

train = pd.read_csv(ROOT / "data/processed/train.csv")
test = pd.read_csv(ROOT / "data/processed/test.csv")
unseen = pd.read_csv(ROOT / "data/processed/test_unseen.csv")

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


weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=tr[LABEL].map(label2id))
CLASS_WEIGHTS = torch.tensor(weights, dtype=torch.float)


class WeightedTrainer(Trainer):
    """Trainer whose loss counts mistakes on rare classes (e.g. P1) more."""
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels_ = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels_, weight=CLASS_WEIGHTS.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


targs = TrainingArguments(
    output_dir=str(ROOT / "checkpoints" / LABEL),
    eval_strategy="epoch", save_strategy="epoch",     # check and save after every pass
    learning_rate=2e-5, num_train_epochs=args_cli.epochs,
    per_device_train_batch_size=16, per_device_eval_batch_size=32,
    weight_decay=0.01, load_best_model_at_end=True,
    metric_for_best_model="macro_f1", save_total_limit=1,
    fp16=torch.cuda.is_available(), report_to="none", seed=42)

TrainerClass = WeightedTrainer if args_cli.weighted else Trainer
trainer = TrainerClass(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                       data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
                       callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
trainer.train()

normal = trainer.evaluate(test_ds)
hard = trainer.evaluate(unseen_ds)
print("Normal test:", normal)
print("Unseen-scenario test:", hard)

out = ROOT / "models" / f"distilbert_{LABEL}"
trainer.save_model(str(out))
tok.save_pretrained(str(out))
(ROOT / "reports").mkdir(exist_ok=True)
summary = {"label": LABEL, "weighted": args_cli.weighted,
           "test_macro_f1": round(normal["eval_macro_f1"], 3),
           "unseen_macro_f1": round(hard["eval_macro_f1"], 3)}
(ROOT / "reports" / f"distilbert_{LABEL}.json").write_text(json.dumps(summary, indent=2))
print("Saved model to", out, "\n", summary)
