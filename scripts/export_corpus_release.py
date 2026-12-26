"""Turn the collector's private output into the public corpus files (IDs, metadata, features, silver labels; no text).

Run this on the machine that holds the collector output (e.g. your Google Drive):

    python scripts/export_corpus_release.py \
        --clean eduarabia_v2/output/eduarabia_v2_clean_YYYYMMDD.csv \
        --videos eduarabia_v2/metadata/videos.csv \
        --out data/corpus

Writes
  data/corpus/eduarabia_v2_comments.csv.gz   one row per comment (280,004 rows)
  data/corpus/eduarabia_v2_videos.csv        one row per video (800 rows)
The comment text, raw author/channel IDs and anything that could identify a person are never written.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eduarabia import lexicon_label, normalize  # noqa: E402

COMMENT_COLS = ["comment_id", "video_id", "parent_id", "is_reply", "author_hash", "published_at", "like_count",
                "reply_count", "subject", "grade_level", "query_region", "channel_hash", "is_short",
                "n_words", "arabic_ratio", "has_question", "code_switching", "n_emojis", "has_url", "has_timestamp",
                "dialect_marker", "n_dialect_markers"]
VIDEO_COLS = ["video_id", "subject", "subject_source", "source", "grade_level", "query_region", "channel_title",
              "title", "duration_sec", "view_count", "published_at", "is_short"]
PRIVATE = {"text_original", "text_clean", "author_name", "author_channel_id", "channel_id", "author_display_name"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "corpus"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.clean)
    text_col = "text_original" if "text_original" in df else "text_clean"
    df["lexicon_label_silver"] = df[text_col].map(normalize).map(lexicon_label)
    keep = [c for c in COMMENT_COLS if c in df.columns] + ["lexicon_label_silver"]
    missing = [c for c in COMMENT_COLS if c not in df.columns]
    if missing:
        print("note: columns not found in the clean file and skipped:", missing)
    pub = df[keep]
    assert not (set(pub.columns) & PRIVATE), "private column in release"
    pub.to_csv(out / "eduarabia_v2_comments.csv.gz", index=False, compression="gzip")

    v = pd.read_csv(a.videos)
    v = v[v.video_id.isin(set(df.video_id))]
    v[[c for c in VIDEO_COLS if c in v.columns]].to_csv(out / "eduarabia_v2_videos.csv", index=False)
    print(f"{len(pub):,} comments from {pub.video_id.nunique()} videos written to {out}")
    print(pub.lexicon_label_silver.value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
