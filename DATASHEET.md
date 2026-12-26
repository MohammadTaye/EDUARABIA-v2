# Datasheet for EDUARABIA v2

Following *Datasheets for Datasets* (Gebru et al., 2021, Communications of the ACM 64(12), 86–92).

## Motivation

**For what purpose was the dataset created?** To support research on sentiment and communicative behaviour in Arabic
educational discourse. Existing Arabic sentiment datasets cover general social media, news, reviews or travel and
lack educational vocabulary, pedagogical functions and multi-subject coverage.

**Who created it and who funded it?** Mohammad Mustafa Taye (Philadelphia University, Jordan). No external funding.

## Composition

**What do the instances represent?** Public comments and replies posted under Arabic educational YouTube videos.

**How many instances are there?**
* Corpus: 280,004 comments after cleaning (360,082 collected), 800 videos, 355 channels.
* Subjects (10): Mathematics, Computer Science, Chemistry, Arabic Grammar, Physics, Biology, English Language, Islamic Studies, Medicine, AI / general education.
* Human-labelled subset: 2,782 comments (274–286 per subject): 500 gold test + 2,282 training.

**What data does each instance consist of?** Comment ID, video ID, reply flag, pseudonymous author hash, timestamp,
like count, subject, grade level, region of the discovery query, descriptive features (word count, Arabic-script ratio,
question, code-switching, emoji, URL, timestamp, dialect marker) and a lexicon-based silver sentiment label.
Labelled comments additionally have human sentiment and communicative-function labels.

**Is there a label?**
* Silver: lexicon label for every comment (descriptive statistics only — **not ground truth**).
* Gold test: two independent annotators + adjudication of disagreements.
* Training: one screened annotator (1,666) or two annotators in agreement (616).
* Auxiliary: first-pass lexicon and AI-assisted labels for the 2,782 comments, released only for the label-quality ablation.

Label distribution of the human-labelled subset: neutral 1,479 (53.2%), positive 891 (32.0%), negative 412 (14.8%).
Gold test set: positive 197, neutral 191, negative 112.

**Is any information missing?** Comment texts (not redistributed). Comments deleted after collection can no longer be rehydrated.

**Recommended splits.** `train_human_2282.csv` for training and `gold_test_500.csv` for testing only. Do not tune on
the gold set. For model selection hold out part of the training set.

**Errors, noise or redundancy.** Exact and near-duplicates (cosine ≥ 0.85, per video) were removed. Sentiment is
subjective: gold annotators agreed on 75.2% of items (κ = 0.61). Dialect markers are heuristic.

**Confidential or offensive data?** Some comments contain insults or offensive language, as is usual for social media.

**Does it identify individuals?** Author names are not stored and author channel IDs are replaced by salted SHA-256
hashes (12 hex characters). Comment IDs can be used to retrieve public comments from YouTube.

## Collection process

* **How was the data acquired?** YouTube Data API v3, in three stages: 39 curated seed videos, expansion through up to
  150 recent uploads of each seed channel, and 48 region-targeted Arabic search queries. Videos were kept if their
  subject could be verified and comments were enabled; at most 500 comments per video were collected.
* **Time frame.** Collection in 2026.
* **Cleaning.** Spam and self-promotion removal; Arabic-script ratio ≥ 0.5; 2–300 words; exact and near-duplicate removal.
* **Ethical review.** Public data, no interaction with users, pseudonymisation, no text redistribution.

## Annotation

* **Guidelines.** `annotation/GUIDELINES.md` (Arabic), rules R1–R8 plus addendum R9–R13 written after calibration.
* **Annotators.** Native Arabic speakers. Candidate annotators passed a 10-item screening test; quality was monitored
  with hidden control items with known answers (threshold κ ≥ 0.40). Of six student annotators two passed; their
  agreed labels form batch B. The main annotator reached 90% accuracy (κ = 0.85) on the control items.
* **AI use.** Annotators were instructed not to use AI tools. AI-assisted labels exist only in the auxiliary file. An AI
  model assisted the adjudication of the 124 gold disagreements; every adjudicated label was reviewed by a human.

## Uses

* **Intended:** Arabic sentiment and communicative-function classification; educational discourse analysis; studies of label quality and LLM-assisted annotation.
* **Not intended:** profiling or surveillance of individual commenters, teachers or channels; high-stakes decisions about students or teachers.
* **Known limitations:** lexicon-based corpus statistics overestimate the neutral class; dialect labels are heuristic; YouTube's comment ranking and moderation affect which comments are visible.

## Distribution and maintenance

* **Distribution:** GitHub (and Hugging Face), IDs and labels only.
* **Licence:** annotations CC BY 4.0, code MIT.
* **Maintenance:** the author; issues and removal requests through the GitHub issue tracker.
