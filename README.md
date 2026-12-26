# EDUARABIA v2

**A multi-subject corpus and validated benchmark for sentiment and communicative-function analysis of Arabic educational YouTube comments**

Mohammad Mustafa Taye — Software Engineering, Philadelphia University, Amman, Jordan
([ORCID 0009-0000-9248-7423](https://orcid.org/0009-0000-9248-7423))

---

## What is in this repository

| | Content |
|---|---|
| **Corpus** | 280,004 cleaned Arabic comments (from 360,082 collected) on 800 educational videos from 355 channels, 10 subjects. Released as comment/video IDs + metadata + features + lexicon (silver) labels. |
| **Human labels** | 2,782 comments labelled for sentiment (positive / neutral / negative) and one of nine communicative functions. |
| **Gold test set** | 500 comments labelled independently by two annotators (raw agreement 75.2%, Cohen's κ = 0.61); the 124 disagreements were adjudicated. Both annotators' labels are released. |
| **Training set** | 2,282 human-labelled comments: 1,666 from a screened annotator (90% accuracy, κ = 0.85 on hidden control items) and 616 on which two further annotators agreed. |
| **Code** | YouTube collector, preprocessing, lexicon, corpus analysis, the full benchmark, and a Colab notebook for MARBERTv2. |

Comment **texts are not redistributed** (YouTube API terms of service). `scripts/hydrate_comments.py` downloads them
from the IDs with your own API key (~56 quota units for the 2,782 labelled comments).

## Main results (gold test set, n = 500)

| Model (trained on 2,282 human labels) | Accuracy | Macro-F1 [95% CI] | Macro-F1, 376 agreed items |
|---|---|---|---|
| **MARBERTv2** (mean ± SD, 3 seeds) | 0.833 ± 0.004 | **0.822 ± 0.008** | 0.839 |
| MARBERTv2 (3-seed ensemble) | 0.840 | 0.827 [0.789–0.858] | 0.845 |
| Logistic Regression (TF-IDF word + char) | 0.734 | 0.707 [0.665–0.748] | 0.759 |
| Linear SVM | 0.734 | 0.703 [0.660–0.745] | 0.766 |
| Complement NB | 0.710 | 0.670 | 0.696 |
| Keyword lexicon (no training) | 0.670 | 0.660 | 0.710 |
| XGBoost | 0.694 | 0.654 | 0.727 |
| Majority class | 0.382 | 0.184 | 0.215 |

MARBERTv2 is significantly better than every classical model (exact McNemar, Holm-adjusted p < 10⁻⁵) and better than Logistic Regression in all ten subjects. Training the linear models on AI-assisted labels for the **same** 2,282 comments lowers macro-F1 to 0.628–0.636
(Table 9), and holding out each subject in turn does not lower performance (Table 10).
All tables are in [`results/`](results/).

## Repository layout

```
data/
  gold_test_500.csv              500 gold comments: both annotators' labels, adjudicated label, categories
  train_human_2282.csv           2,282 human-labelled training comments
  auxiliary_labels_NOT_GOLD.csv  lexicon first-pass and AI-assisted labels (for the label-quality ablation only)
  corpus/                        full-corpus IDs + metadata (created by scripts/export_corpus_release.py)
annotation/GUIDELINES.md         annotation guidelines (Arabic) with rules R1–R13
collector/                       YouTube Data API v3 collector (script + Colab notebook)
src/eduarabia/                   normalisation and lexicon
scripts/
  hydrate_comments.py            IDs -> texts (needs YOUTUBE_API_KEY)
  run_benchmark.py               reproduces Tables 8-10, McNemar, learning curve, Figure 5
  corpus_analysis.py             corpus-level statistics (needs the collector output)
  export_corpus_release.py       builds the public corpus files from the private collector output
  make_marbert_inputs.py         prepares the inputs of the MARBERTv2 notebook
notebooks/EDUARABIA_MARBERTv2_human_labels.ipynb   fine-tunes MARBERTv2 on a Colab GPU
results/                         tables, figure and MARBERTv2 predictions/metrics reported in the paper
DATASHEET.md                     datasheet (Gebru et al., 2021)
```

## Reproduce the benchmark

```bash
git clone https://github.com/MohammadTaye/EDUARABIA-v2.git && cd EDUARABIA-v2
pip install -r requirements.txt
export YOUTUBE_API_KEY=your_key            # Colab: use the Secrets panel, never paste the key in code
python scripts/hydrate_comments.py         # -> data/texts.csv
python scripts/run_benchmark.py            # -> results/  (about 5 minutes on a laptop CPU)
```

Comments deleted on YouTube after collection cannot be rehydrated; the benchmark script reports how many are missing,
so a re-run can differ slightly from the published numbers. The original texts of the labelled subset are available
to researchers on request for non-commercial research (contact the author).

### MARBERTv2

```bash
python scripts/make_marbert_inputs.py      # -> notebooks/train_human.csv, notebooks/test_gold.csv
```
Open `notebooks/EDUARABIA_MARBERTv2_human_labels.ipynb` in Google Colab, choose a T4 GPU, upload the two CSV files and run all cells (≈20 minutes).

### Collect a new corpus

`collector/collector.py` (or the notebook version) discovers videos through seed videos, teacher channels and
region-targeted search, collects comments, cleans them and writes a stratified annotation sample. It reads the API key
from Colab Secrets or the `YOUTUBE_API_KEY` environment variable and pseudonymises author IDs with a salted SHA-256;
set your own secret salt in `EDUARABIA_SALT` and do not publish it.

## Label definitions

* **Sentiment:** `positive` (praise, thanks, understanding, success), `neutral` (questions, requests, information, general prayers, off-topic), `negative` (confusion, difficulty, complaints, criticism, frustration).
* **Communicative function:** `Gratitude_Praise`, `Question_Content`, `Request_Resource`, `Confusion_Difficulty`, `Criticism_Suggestion`, `Answer_Help_Peer`, `Personal_Experience`, `Religious_Social`, `Off_Topic_Other`.

See [`annotation/GUIDELINES.md`](annotation/GUIDELINES.md) for definitions, examples and the rules for difficult cases.

## Ethics and privacy

Only public comments were collected. Author names are never stored and author channel IDs are replaced by salted
hashes. No comment text is redistributed. Do not attempt to re-identify commenters. If you are the author of a
comment and want it removed from the ID list, open an issue or contact the author.

## Use of AI tools

An AI model was used to produce the *auxiliary* (non-gold) labels in `auxiliary_labels_NOT_GOLD.csv` and to assist
the adjudication of the 124 gold-set disagreements, which a human then reviewed. All training and test labels used in
the benchmark were produced by human annotators working without AI tools.

## Licence

* Code: MIT (see `LICENSE`).
* Annotations, IDs and metadata: CC BY 4.0 (see `DATA_LICENSE.md`). YouTube content itself remains subject to YouTube's terms.

## Citation

If you use EDUARABIA, please cite the paper (see `CITATION.cff`).
