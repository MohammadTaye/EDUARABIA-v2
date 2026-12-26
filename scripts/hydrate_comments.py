"""Rehydrate comment texts from YouTube comment IDs (YouTube Data API v3).

The public release contains IDs and labels only, in line with YouTube's terms of service.
This script downloads the current text of every labelled comment.

    export YOUTUBE_API_KEY=...        # never commit your key
    python scripts/hydrate_comments.py --out data/texts.csv

Cost: comments.list costs 1 quota unit per call of up to 50 IDs, so the 2,782 labelled comments need ~56 units.
Comments deleted or hidden by their authors since collection are reported as missing.
Use --ids to hydrate another ID list (e.g. the full corpus file, ~5,600 units).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=[str(ROOT / "data" / "gold_test_500.csv"),
                                                 str(ROOT / "data" / "train_human_2282.csv")],
                    help="CSV files with a comment_id column")
    ap.add_argument("--out", default=str(ROOT / "data" / "texts.csv"))
    ap.add_argument("--sleep", type=float, default=0.1)
    a = ap.parse_args()

    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        sys.exit("Set the YOUTUBE_API_KEY environment variable first (do not hard-code it).")
    try:
        from googleapiclient.discovery import build
    except ImportError:
        sys.exit("pip install google-api-python-client")
    yt = build("youtube", "v3", developerKey=key, cache_discovery=False)

    ids = pd.unique(pd.concat([pd.read_csv(f, usecols=["comment_id"]).comment_id for f in a.ids]).astype(str))
    out = Path(a.out)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["comment_id", "text_original"])
    todo = [i for i in ids if i not in set(done.comment_id.astype(str))]
    print(f"{len(ids)} IDs, {len(done)} already hydrated, {len(todo)} to fetch")

    rows = []
    for k in range(0, len(todo), 50):
        batch = todo[k:k + 50]
        resp = yt.comments().list(part="snippet", id=",".join(batch), textFormat="plainText", maxResults=50).execute()
        for it in resp.get("items", []):
            rows.append({"comment_id": it["id"], "text_original": it["snippet"].get("textOriginal", "")})
        if (k // 50) % 10 == 0:
            print(f"  {k + len(batch)}/{len(todo)}")
        time.sleep(a.sleep)

    res = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("comment_id")
    res.to_csv(out, index=False, encoding="utf-8")
    missing = len(ids) - len(res)
    print(f"Saved {len(res)} texts to {out}; {missing} comments are no longer available on YouTube.")


if __name__ == "__main__":
    main()
