"""Join rehydrated texts to the labels and write the two files the MARBERTv2 Colab notebook expects.

    python scripts/make_marbert_inputs.py          # -> notebooks/train_human.csv, notebooks/test_gold.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
texts = pd.read_csv(D / "texts.csv")
tr = pd.read_csv(D / "train_human_2282.csv").merge(texts, on="comment_id")
te = pd.read_csv(D / "gold_test_500.csv").merge(texts, on="comment_id")
tr[["comment_id", "subject", "text_original", "label", "source"]].to_csv(ROOT / "notebooks" / "train_human.csv", index=False)
te = te.rename(columns={"annotators_agree": "human_agreed"})
te[["comment_id", "subject", "text_original", "label", "human_agreed"]].to_csv(ROOT / "notebooks" / "test_gold.csv", index=False)
print(f"train {len(tr)}, test {len(te)} written to notebooks/")
