# Full corpus (IDs and metadata)

Create the two files here with

    python scripts/export_corpus_release.py --clean <collector clean CSV> --videos <videos.csv> --out data/corpus

* `eduarabia_v2_comments.csv.gz` – 280,004 comments: IDs, video, reply flag, author hash, date, likes, subject,
  grade, region, features, dialect marker and lexicon (silver) label. No text.
* `eduarabia_v2_videos.csv` – 800 videos with subject, grade, channel title, duration, views and date.

The silver labels are for descriptive statistics only; they are not ground truth.
