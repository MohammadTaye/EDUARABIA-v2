# %% [markdown]
# # EDUARABIA v2 — Analysis & Benchmark Notebook
# ## التحليل والتجارب على البيانات الموسّعة
#
# Input: the clean CSV produced by the collector (`eduarabia_v2/output/eduarabia_v2_clean_*.csv`) and,
# once ready, the annotated Excel files from the three annotators.
#
# **Why this notebook changes the experimental design (important for the paper):**
# In v1 the `sentiment` column was produced by a keyword lexicon (`positive_words` / `negative_words`).
# Training XGBoost/SVM on those labels and testing on the same kind of labels means the models
# only *re-learn the keyword list* — this is why accuracy reached 99%. Reviewers will notice.
# Here we therefore:
#
# 1. keep the lexicon output as **silver labels** (used only for descriptive statistics and to show the circularity),
# 2. use **human (gold) labels** from 3 annotators for all reported model results, with Cohen's & Fleiss' κ,
# 3. split **by video** (no comments of the same video in both train and test),
# 4. report **macro-F1** (fair under imbalance) with bootstrap CIs and McNemar tests,
# 5. add **cross-subject generalisation** (train on N-1 subjects, test on the unseen one) — a new contribution,
# 6. add a learning curve, error analysis and an optional Arabic transformer (MARBERTv2 / CAMeLBERT).

# %%
# ============================================================
# 1) SETUP — الإعداد
# ============================================================
# !pip install -q pandas numpy scikit-learn scipy matplotlib seaborn openpyxl xgboost
import os, re, glob, json, warnings
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (f1_score, accuracy_score, classification_report, confusion_matrix,
                             cohen_kappa_score)
warnings.filterwarnings("ignore")

BASE        = Path("eduarabia_v2")
OUT_DIR     = BASE / "output"
FIG_DIR     = BASE / "figures";  FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR     = BASE / "tables";   TAB_DIR.mkdir(parents=True, exist_ok=True)
SEED        = 42
LABELS      = ["negative", "neutral", "positive"]
N_FOLDS     = 5
N_BOOT      = 1000
RUN_TRANSFORMER = False     # set True on a Colab GPU runtime

# Annotation files: either ONE Excel with columns sentiment_A1..A3 filled,
# or THREE Excel files (one per annotator) — list them here.
ANNOTATION_FILES = sorted(glob.glob(str(OUT_DIR / "annotation_done*.xlsx")))

# Arabic text in matplotlib: reshape so letters join and read right-to-left (optional libs).
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    def ar(s): return get_display(arabic_reshaper.reshape(str(s)))
except ImportError:            # !pip install arabic-reshaper python-bidi   for nicer labels
    def ar(s): return str(s)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
matplotlib.rcParams["figure.dpi"] = 120

def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.show()

# %%
# ============================================================
# 2) LOAD DATA — تحميل البيانات
# ============================================================
files = sorted(glob.glob(str(OUT_DIR / "eduarabia_v2_clean_*.csv")))
assert files, "Run the collector notebook first."
df = pd.read_csv(files[-1])
df["text_clean"] = df["text_clean"].fillna("").astype(str)
print(f"Loaded {files[-1]}  ->  {len(df):,} comments | {df['video_id'].nunique()} videos | "
      f"{df['subject'].nunique()} subjects")
df.groupby("subject").agg(videos=("video_id", "nunique"), comments=("comment_id", "size")) \
  .sort_values("comments", ascending=False)

# %%
# ============================================================
# 3) SILVER LABELS (lexicon) — تسميات آلية أولية
# ============================================================
# Improved over v1: phrase-level cues, negation ("مش حلو", "ما فهمت"), dialect variants.
# These are used for DESCRIPTIVE statistics only — never as ground truth for model evaluation.
POS = ["شكرا", "شكر", "جزاك", "جزاكم", "بارك الله", "مشكور", "يعطيك العافيه", "رايع", "ممتاز",
       "جميل", "عظيم", "مبدع", "افضل", "احسن", "الله يحفظك", "الله يسعدك", "تسلم", "حبيت", "احب",
       "فهمت", "وضح", "واضح", "سهل", "مفيد", "استفدت", "ابداع", "روعه", "اسطوره", "عاش", "برافو",
       "حلو", "تحفه", "متميز", "اخيرا فهمت", "ربنا يكرمك", "وفقك الله", "الله يجزيك"]
NEG = ["ما فهمت", "مافهمت", "مش فاهم", "مو فاهم", "مش فاهمه", "لم افهم", "ما وضح", "مش واضح",
       "غير واضح", "صعب", "معقد", "ممل", "سيء", "سيي", "زفت", "غلط", "خطا", "مشكله", "للاسف",
       "ضعيف", "سريع جدا", "مش مفهوم", "مش حلو", "تعبت", "زهقت", "ملل", "الصوت واطي",
       "الصوت مش", "ما استفدت", "مضيعه", "فاشل", "تشتت", "لخبط", "كرهت"]
NEGATORS = r"(?:مش|مو|ما|لا|ليس|مب|موش|ماهو)\s+"

def lexicon_sentiment(text):
    t = f" {text} "
    neg = sum(1 for w in NEG if w in t)
    # a positive cue preceded by a negator counts as negative ("مش واضح", "ما فهمت")
    pos = 0
    for w in POS:
        if w in t:
            if re.search(NEGATORS + re.escape(w), t):
                neg += 1
            else:
                pos += 1
    if neg > pos:
        return "negative"
    if pos > neg:
        return "positive"
    return "neutral"

CATEGORY_RULES = [   # (category, regex) — first match wins; order matters
    ("Confusion_Difficulty", r"ما فهمت|مافهمت|مش فاهم|مو فاهم|لم افهم|صعب|معقد|مش واضح|لخبط"),
    ("Criticism_Suggestion", r"الصوت|المايك|الاضاءه|سريع جدا|ياريت|يا ريت|اقتراح|انصح|لو سمحت تبطي|بطيء"),
    ("Request_Resource",     r"ممكن (فيديو|درس|شرح|ملف|حلقه)|نريد|نبي|عايزين|بدنا|pdf|ملخص|الجزء الثاني|كمل|كملي|التكمله"),
    ("Question_Content",     r"[?؟]|^(كيف|ليش|ليه|لماذا|ازاي|هل|متي|وين|فين|ماذا|شو|ايش|وش|ليه)\b"),
    ("Gratitude_Praise",     r"شكر|جزاك|بارك الله|مشكور|تسلم|رايع|ممتاز|مبدع|الله يحفظك|ربنا يكرمك|ابداع|عاش"),
    ("Personal_Experience",  r"(انا|أنا) (طالب|طالبه|بدرس|ادرس)|جبت|نجحت|امتحان|الامتحان|درجه|علامه|معدل"),
    ("Religious_Social",     r"اللهم|ان شاء الله|السلام عليكم|الحمد لله|سبحان|يارب"),
]
def rule_category(text):
    for name, pat in CATEGORY_RULES:
        if re.search(pat, text):
            return name
    return "Other"

df["sentiment_silver"] = df["text_clean"].map(lexicon_sentiment)
df["category_silver"]  = df["text_clean"].map(rule_category)
print(df["sentiment_silver"].value_counts(normalize=True).round(3))

# %%
# ============================================================
# 4) DESCRIPTIVE ANALYSIS BY SUBJECT — التحليل الوصفي حسب المادة
# ============================================================
# 4.1 Corpus table (Table 3 of the paper, v2)
corpus = df.groupby("subject").agg(
    videos=("video_id", "nunique"), comments=("comment_id", "size"),
    avg_words=("n_words", "mean"), questions=("has_question", "mean"),
    code_switch=("code_switching", "mean"), replies=("is_reply", "mean"),
    median_likes=("like_count", "median"))
for c in ["questions", "code_switch", "replies"]:
    corpus[c] = (corpus[c] * 100).round(1)
corpus["avg_words"] = corpus["avg_words"].round(1)
corpus.to_csv(TAB_DIR / "T_corpus_by_subject.csv", encoding="utf-8-sig")
display(corpus) if "display" in dir() else print(corpus)

# 4.2 Silver sentiment by subject + chi-square test of independence (does sentiment depend on subject?)
ct = pd.crosstab(df["subject"], df["sentiment_silver"])
chi2, p, dof, _ = stats.chi2_contingency(ct)
cramers_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
print(f"Sentiment x Subject: chi2={chi2:.1f}, dof={dof}, p={p:.2e}, Cramér's V={cramers_v:.3f}")
pct = (pd.crosstab(df["subject"], df["sentiment_silver"], normalize="index") * 100).round(1)
pct.to_csv(TAB_DIR / "T_sentiment_by_subject_silver.csv", encoding="utf-8-sig")

ax = pct[LABELS].plot(kind="barh", stacked=True, figsize=(8, 4.5),
                      color=["#c0392b", "#95a5a6", "#27ae60"])
ax.set_xlabel("% of comments (silver labels)"); ax.set_ylabel("")
ax.legend(title="", bbox_to_anchor=(1, 1)); ax.set_title("Sentiment distribution by subject")
save_fig("F_sentiment_by_subject")

# 4.3 Communicative category by subject (heatmap)
cat = (pd.crosstab(df["subject"], df["category_silver"], normalize="index") * 100).round(1)
cat.to_csv(TAB_DIR / "T_category_by_subject_silver.csv", encoding="utf-8-sig")
plt.figure(figsize=(10, 4.8))
sns.heatmap(cat, annot=True, fmt=".0f", cmap="Blues", cbar_kws={"label": "%"})
plt.title("Communicative function by subject (% of subject's comments)"); plt.ylabel(""); plt.xlabel("")
save_fig("F_category_by_subject")

# 4.4 Dialect markers by subject
dia = (pd.crosstab(df["subject"], df["dialect_marker"], normalize="index") * 100).round(1)
dia.to_csv(TAB_DIR / "T_dialect_by_subject.csv", encoding="utf-8-sig")
dia.plot(kind="bar", stacked=True, figsize=(9, 4.5), colormap="tab20")
plt.ylabel("% comments"); plt.title("Dialect markers by subject (heuristic)"); plt.legend(bbox_to_anchor=(1, 1))
save_fig("F_dialect_by_subject")

# 4.5 Comment length distribution per subject
plt.figure(figsize=(9, 4.5))
order = df.groupby("subject")["n_words"].median().sort_values().index
sns.boxplot(data=df, x="subject", y="n_words", order=order, showfliers=False)
plt.xticks(rotation=30, ha="right"); plt.ylabel("words per comment"); plt.xlabel("")
save_fig("F_length_by_subject")

# 4.6 Engagement: which kinds of comments get likes? (Kruskal-Wallis, since likes are skewed)
groups = [g["like_count"].values for _, g in df.groupby("category_silver")]
H, p_kw = stats.kruskal(*groups)
eng = df.groupby("category_silver")["like_count"].agg(["mean", "median", "count"]).round(2) \
        .sort_values("mean", ascending=False)
eng.to_csv(TAB_DIR / "T_likes_by_category.csv", encoding="utf-8-sig")
print(f"Likes by category: Kruskal-Wallis H={H:.1f}, p={p_kw:.2e}"); print(eng)

# 4.7 Grade level (from video titles)
if "grade_level" in df:
    gl = (pd.crosstab(df["grade_level"], df["sentiment_silver"], normalize="index") * 100).round(1)
    gl.to_csv(TAB_DIR / "T_sentiment_by_grade_silver.csv", encoding="utf-8-sig"); print(gl)

# %%
# ============================================================
# 5) GOLD LABELS + INTER-ANNOTATOR AGREEMENT — التسميات البشرية والاتفاق
# ============================================================
def fleiss_kappa(table):
    """table: n_items x n_categories counts (each row sums to n_raters)."""
    table = np.asarray(table, float)
    n = table.sum(1)[0]
    p_j = table.sum(0) / table.sum()
    P_i = ((table ** 2).sum(1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return (P_bar - P_e) / (1 - P_e)

def load_annotations(files):
    """Merge one combined file or several per-annotator files into one frame with A1..A3 columns."""
    if not files:
        return None
    frames = [pd.read_excel(f, sheet_name=0) for f in files]
    if len(frames) == 1:
        ann = frames[0]
    else:   # per-annotator files: take each annotator's own column(s)
        ann = frames[0][["comment_id", "subject", "text_original"]].copy()
        for i, fr in enumerate(frames, 1):
            col = f"sentiment_A{i}"
            src = col if col in fr and fr[col].notna().any() else \
                  [c for c in fr.columns if c.startswith("sentiment_") and fr[c].notna().any()][0]
            ann = ann.merge(fr[["comment_id", src]].rename(columns={src: col}), on="comment_id")
    for c in ["sentiment_A1", "sentiment_A2", "sentiment_A3"]:
        ann[c] = ann[c].astype(str).str.strip().str.lower().replace({"pos": "positive", "neg": "negative",
                                                                      "neu": "neutral", "nan": np.nan})
    return ann.dropna(subset=["sentiment_A1", "sentiment_A2", "sentiment_A3"])

ann = load_annotations(ANNOTATION_FILES)
if ann is not None and len(ann) > 50:
    A = ann[["sentiment_A1", "sentiment_A2", "sentiment_A3"]]
    pair = {f"{a} vs {b}": cohen_kappa_score(A[a], A[b]) for a, b in
            [("sentiment_A1", "sentiment_A2"), ("sentiment_A1", "sentiment_A3"), ("sentiment_A2", "sentiment_A3")]}
    counts = np.stack([(A == l).sum(1) for l in LABELS], 1)
    fk = fleiss_kappa(counts)
    full_agree = (A.nunique(1) == 1).mean()
    iaa = pd.DataFrame({"metric": list(pair) + ["Fleiss kappa", "Full agreement (3/3)", "Majority exists (>=2/3)"],
                        "value": list(pair.values()) + [fk, full_agree, (counts.max(1) >= 2).mean()]}).round(3)
    iaa.to_csv(TAB_DIR / "T_inter_annotator_agreement.csv", index=False); print(iaa)
    # Majority vote; 3-way disagreements are marked for adjudication and excluded until resolved
    maj = A.mode(axis=1)
    ann["sentiment_gold"] = np.where(counts.max(1) >= 2, maj[0], np.nan)
    print(f"Unresolved 3-way disagreements: {ann['sentiment_gold'].isna().sum()} (send to expert)")
    ann[ann["sentiment_gold"].isna()].to_csv(TAB_DIR / "to_adjudicate.csv", index=False, encoding="utf-8-sig")
    gold = df.merge(ann[["comment_id", "sentiment_gold"]].dropna(), on="comment_id")
    LABEL_SOURCE = "gold"
else:
    print("⚠️  No annotation files found -> falling back to SILVER labels.\n"
          "    Results below are only a pipeline test and must NOT be reported as model performance.")
    gold = df.assign(sentiment_gold=df["sentiment_silver"])
    LABEL_SOURCE = "silver"

gold = gold[gold["sentiment_gold"].isin(LABELS)].reset_index(drop=True)
print(f"Evaluation set: {len(gold):,} comments ({LABEL_SOURCE}) | "
      f"{gold['video_id'].nunique()} videos\n{gold['sentiment_gold'].value_counts()}")

# How good is the lexicon against humans? (this is the honest 'rule baseline')
if LABEL_SOURCE == "gold":
    print("\nLexicon vs. human labels:")
    print(classification_report(gold["sentiment_gold"], gold["sentiment_silver"], digits=3))

# %%
# ============================================================
# 6) MODELS + VIDEO-GROUPED CROSS-VALIDATION — النماذج والتحقق المجمّع حسب الفيديو
# ============================================================
def tfidf_features():
    """Word 1-2 grams + char 2-5 grams: char n-grams are robust to dialect spelling variation."""
    return make_union(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=120000, sublinear_tf=True))

class LexiconModel:
    """Wraps the lexicon so it can be evaluated like any other model."""
    def fit(self, X, y): return self
    def predict(self, X): return np.array([lexicon_sentiment(t) for t in X])

def get_models():
    models = {
        "Majority":          make_pipeline(tfidf_features(), DummyClassifier(strategy="most_frequent")),
        "Lexicon (rules)":   LexiconModel(),
        "Complement NB":     make_pipeline(tfidf_features(), ComplementNB(alpha=0.3)),
        "Logistic Reg.":     make_pipeline(tfidf_features(), LogisticRegression(C=4, max_iter=3000,
                                                    class_weight="balanced", random_state=SEED)),
        "Linear SVM":        make_pipeline(tfidf_features(), LinearSVC(C=0.5, class_weight="balanced",
                                                                       random_state=SEED)),
    }
    try:
        from xgboost import XGBClassifier
        class XGBText:
            """XGBoost on TF-IDF with balanced sample weights; maps string labels to ints."""
            def __init__(self):
                self.vec = tfidf_features()
                self.clf = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1,
                                         subsample=0.9, colsample_bytree=0.5, tree_method="hist",
                                         eval_metric="mlogloss", random_state=SEED, n_jobs=-1)
            def fit(self, X, y):
                from sklearn.utils.class_weight import compute_sample_weight
                yi = np.array([LABELS.index(v) for v in y])
                self.clf.fit(self.vec.fit_transform(X), yi, sample_weight=compute_sample_weight("balanced", yi))
                return self
            def predict(self, X):
                return np.array(LABELS)[self.clf.predict(self.vec.transform(X))]
        models["XGBoost"] = XGBText()
    except ImportError:
        print("xgboost not installed -> skipped (pip install xgboost)")
    return models

def evaluate_cv(data, label_col="sentiment_gold", n_folds=N_FOLDS):
    """
    StratifiedGroupKFold: stratified by label, grouped by video -> no video appears in both
    train and test (prevents leakage through near-identical comments under one video).
    Returns per-fold metrics and out-of-fold predictions for every model.
    """
    X, y, g = data["text_clean"].values, data[label_col].values, data["video_id"].values
    n_groups = len(np.unique(g))
    cv = StratifiedGroupKFold(n_splits=min(n_folds, n_groups), shuffle=True, random_state=SEED)
    oof = {m: np.empty(len(y), dtype=object) for m in get_models()}
    rows = []
    for fold, (tr, te) in enumerate(cv.split(X, y, g), 1):
        for name, model in get_models().items():
            model.fit(X[tr], y[tr])
            pred = model.predict(X[te]); oof[name][te] = pred
            f1s = f1_score(y[te], pred, labels=LABELS, average=None, zero_division=0)
            rows.append({"model": name, "fold": fold, "accuracy": accuracy_score(y[te], pred),
                         "macro_f1": f1_score(y[te], pred, average="macro", labels=LABELS, zero_division=0),
                         "weighted_f1": f1_score(y[te], pred, average="weighted", labels=LABELS, zero_division=0),
                         **{f"f1_{l}": v for l, v in zip(LABELS, f1s)}})
        print(f"fold {fold} done")
    return pd.DataFrame(rows), oof

cv_rows, oof = evaluate_cv(gold)
res = cv_rows.groupby("model").agg(["mean", "std"]).drop(columns="fold")
summary = pd.DataFrame({c: res[(c, "mean")].map("{:.3f}".format) + " ± " + res[(c, "std")].map("{:.3f}".format)
                        for c in ["accuracy", "macro_f1", "weighted_f1", "f1_negative", "f1_neutral", "f1_positive"]})
summary = summary.loc[res[("macro_f1", "mean")].sort_values(ascending=False).index]
summary.to_csv(TAB_DIR / f"T_benchmark_{LABEL_SOURCE}.csv", encoding="utf-8-sig")
print(f"\n=== {N_FOLDS}-fold video-grouped CV ({LABEL_SOURCE} labels) ===\n{summary}")

# %%
# ============================================================
# 7) BOOTSTRAP CIs + McNEMAR TESTS — فترات الثقة والدلالة الإحصائية
# ============================================================
y_true = gold["sentiment_gold"].values
rng = np.random.default_rng(SEED)

def bootstrap_ci(y, p, metric, n=N_BOOT):
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(metric(y[i], p[i]))
    return np.mean(vals), np.percentile(vals, 2.5), np.percentile(vals, 97.5)

macro  = lambda y, p: f1_score(y, p, average="macro", labels=LABELS, zero_division=0)
neg_f1 = lambda y, p: f1_score(y, p, labels=["negative"], average="macro", zero_division=0)
boot = []
for m, p in oof.items():
    a = bootstrap_ci(y_true, p, macro); b = bootstrap_ci(y_true, p, neg_f1)
    boot.append({"model": m, "macro_f1": a[0], "macro_lo": a[1], "macro_hi": a[2],
                 "neg_f1": b[0], "neg_lo": b[1], "neg_hi": b[2]})
boot = pd.DataFrame(boot).sort_values("macro_f1", ascending=False).round(3)
boot.to_csv(TAB_DIR / f"T_bootstrap_{LABEL_SOURCE}.csv", index=False); print(boot)

def mcnemar(y, p1, p2):
    """Exact McNemar test on out-of-fold predictions (b = only model 1 right, c = only model 2 right)."""
    r1, r2 = p1 == y, p2 == y
    b, c = int((r1 & ~r2).sum()), int((~r1 & r2).sum())
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p

names = [m for m in boot["model"] if m != "Majority"]
mc = []
for i, a in enumerate(names):
    for bname in names[i + 1:]:
        b_, c_, p_ = mcnemar(y_true, oof[a], oof[bname])
        mc.append({"comparison": f"{a} vs {bname}", "only_A_correct": b_, "only_B_correct": c_, "p_value": p_})
mc = pd.DataFrame(mc)
mc["p_holm"] = np.minimum(1, np.sort(mc["p_value"]) * (len(mc) - np.arange(len(mc))))[np.argsort(np.argsort(mc["p_value"]))]
mc["significant_0.05"] = mc["p_holm"] < 0.05
mc.round(4).to_csv(TAB_DIR / f"T_mcnemar_{LABEL_SOURCE}.csv", index=False); print(mc.round(4))

# Figure: macro-F1 with 95% CI
plt.figure(figsize=(7, 4))
plt.errorbar(boot["macro_f1"], boot["model"], xerr=[boot["macro_f1"] - boot["macro_lo"], boot["macro_hi"] - boot["macro_f1"]],
             fmt="o", capsize=4)
plt.xlabel("Macro-F1 (95% bootstrap CI)"); plt.gca().invert_yaxis()
save_fig(f"F_model_ci_{LABEL_SOURCE}")

# Confusion matrix of the best model
best = boot.iloc[0]["model"]
cm = confusion_matrix(y_true, oof[best], labels=LABELS, normalize="true")
plt.figure(figsize=(4.8, 4))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"{best} (row-normalised)")
save_fig(f"F_confusion_{LABEL_SOURCE}")

# %%
# ============================================================
# 8) CROSS-SUBJECT GENERALISATION — التعميم بين المواد (new contribution)
# ============================================================
# Leave-one-subject-out: train on all other subjects, test on the held-out subject.
# Compare with in-subject CV to quantify the domain-shift penalty.
def loso(data, model_name="Logistic Reg.", label_col="sentiment_gold", min_test=30):
    rows = []
    for s in sorted(data["subject"].unique()):
        te = data["subject"] == s
        if te.sum() < min_test or data.loc[te, label_col].nunique() < 2:
            continue
        model = get_models()[model_name]
        model.fit(data.loc[~te, "text_clean"].values, data.loc[~te, label_col].values)
        pred = model.predict(data.loc[te, "text_clean"].values)
        yt = data.loc[te, label_col].values
        rows.append({"held_out_subject": s, "n_test": int(te.sum()),
                     "macro_f1": f1_score(yt, pred, average="macro", labels=LABELS, zero_division=0),
                     "f1_negative": f1_score(yt, pred, labels=["negative"], average="macro", zero_division=0),
                     "accuracy": accuracy_score(yt, pred)})
    return pd.DataFrame(rows)

loso_tab = pd.concat([loso(gold, m).assign(model=m) for m in ["Logistic Reg.", "Linear SVM"]])
loso_tab.round(3).to_csv(TAB_DIR / f"T_cross_subject_{LABEL_SOURCE}.csv", index=False)
print(loso_tab.round(3).to_string(index=False))
in_domain = res[("macro_f1", "mean")]
plt.figure(figsize=(8, 4))
sns.barplot(data=loso_tab, x="held_out_subject", y="macro_f1", hue="model")
for m, c in zip(["Logistic Reg.", "Linear SVM"], ["C0", "C1"]):
    if m in in_domain: plt.axhline(in_domain[m], ls="--", color=c, lw=1)
plt.xticks(rotation=30, ha="right"); plt.ylabel("Macro-F1 on unseen subject"); plt.xlabel("")
plt.title("Cross-subject generalisation (dashed = in-domain CV)")
save_fig(f"F_cross_subject_{LABEL_SOURCE}")

# %%
# ============================================================
# 9) LEARNING CURVE — منحنى التعلم (how much annotation is enough?)
# ============================================================
from sklearn.model_selection import GroupShuffleSplit
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
tr_idx, te_idx = next(gss.split(gold, gold["sentiment_gold"], gold["video_id"]))
tr, te = gold.iloc[tr_idx], gold.iloc[te_idx]
lc = []
for frac in [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]:
    for rep in range(3):
        sub = tr.sample(frac=frac, random_state=SEED + rep)
        if sub["sentiment_gold"].nunique() < 2:
            continue
        for m in ["Logistic Reg.", "Linear SVM"]:
            model = get_models()[m].fit(sub["text_clean"].values, sub["sentiment_gold"].values)
            lc.append({"train_size": len(sub), "model": m,
                       "macro_f1": macro(te["sentiment_gold"].values, model.predict(te["text_clean"].values))})
lc = pd.DataFrame(lc)
plt.figure(figsize=(6.5, 4))
sns.lineplot(data=lc, x="train_size", y="macro_f1", hue="model", marker="o", errorbar="sd")
plt.xlabel("Training comments"); plt.ylabel("Macro-F1 (held-out videos)")
save_fig(f"F_learning_curve_{LABEL_SOURCE}")

# %%
# ============================================================
# 10) ERROR ANALYSIS — تحليل الأخطاء
# ============================================================
err = gold.assign(pred=oof[best])
err = err[err["pred"] != err["sentiment_gold"]]
err_tab = err.groupby(["sentiment_gold", "pred"]).size().unstack(fill_value=0)
print(f"Errors of {best}:\n{err_tab}")
cols = ["subject", "text_original", "sentiment_gold", "pred", "dialect_marker", "code_switching", "n_words"]
err[cols].sample(min(150, len(err)), random_state=SEED) \
   .to_csv(TAB_DIR / f"error_examples_{LABEL_SOURCE}.csv", index=False, encoding="utf-8-sig")
# Error rate by dialect marker and by code-switching (are dialect comments harder?)
by = gold.assign(wrong=oof[best] != gold["sentiment_gold"])
print(by.groupby("dialect_marker")["wrong"].agg(["mean", "size"]).round(3))
print(by.groupby("code_switching")["wrong"].agg(["mean", "size"]).round(3))

# %%
# ============================================================
# 11) CIRCULARITY CHECK — لماذا كانت نتائج النسخة الأولى 99%؟
# ============================================================
# Train/test on SILVER labels with the same pipeline. Near-perfect scores here mean the model is
# simply reconstructing the keyword lexicon — report this in the paper as a sanity check.
silver = df.sample(min(len(df), 20000), random_state=SEED)
silver_rows, _ = evaluate_cv(silver.rename(columns={"sentiment_silver": "y"}), label_col="y", n_folds=3)
circ = silver_rows.groupby("model")[["accuracy", "macro_f1"]].mean().round(3)
circ.to_csv(TAB_DIR / "T_circularity_check.csv"); print(circ)

# %%
# ============================================================
# 12) OPTIONAL: ARABIC TRANSFORMER — نموذج المحولات (GPU)
# ============================================================
# Runtime > Change runtime type > T4 GPU, then set RUN_TRANSFORMER = True.
# Uses the same video-grouped split as the learning curve (train = tr, test = te).
if RUN_TRANSFORMER:
    # !pip install -q transformers datasets accelerate
    import torch
    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              TrainingArguments, Trainer, DataCollatorWithPadding)
    MODEL = "UBC-NLP/MARBERTv2"        # dialect-aware; alt: "CAMeL-Lab/bert-base-arabic-camelbert-da"
    tok = AutoTokenizer.from_pretrained(MODEL)
    l2i = {l: i for i, l in enumerate(LABELS)}
    def to_ds(d):
        ds = Dataset.from_dict({"text": d["text_original"].astype(str).tolist(),
                                "label": d["sentiment_gold"].map(l2i).tolist()})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=128), batched=True)
    tr_ds, te_ds = to_ds(tr), to_ds(te)
    counts = tr["sentiment_gold"].value_counts().reindex(LABELS).values
    w = torch.tensor(len(tr) / (len(LABELS) * counts), dtype=torch.float)
    class WTrainer(Trainer):     # class-weighted loss for the imbalance
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels"); out = model(**inputs)
            loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=w.to(out.logits.device))
            return (loss, out) if return_outputs else loss
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3)
    args = TrainingArguments("tf_out", per_device_train_batch_size=32, per_device_eval_batch_size=64,
                             num_train_epochs=4, learning_rate=2e-5, weight_decay=0.01, warmup_ratio=0.1,
                             eval_strategy="epoch", save_strategy="no", seed=SEED, report_to=[],
                             fp16=torch.cuda.is_available())
    trainer = WTrainer(model=model, args=args, train_dataset=tr_ds, eval_dataset=te_ds,
                       data_collator=DataCollatorWithPadding(tok))
    trainer.train()
    pred = np.array(LABELS)[trainer.predict(te_ds).predictions.argmax(1)]
    print(classification_report(te["sentiment_gold"], pred, digits=3))
    # Same split for the classical models -> fair comparison
    for m in ["Logistic Reg.", "Linear SVM"]:
        mm = get_models()[m].fit(tr["text_clean"].values, tr["sentiment_gold"].values)
        print(m, "macro-F1:", round(macro(te["sentiment_gold"].values, mm.predict(te["text_clean"].values)), 3))

# %%
# ============================================================
# 13) EXPORT FINAL DATASET RELEASE — تصدير نسخة النشر
# ============================================================
release_cols = ["comment_id", "video_id", "subject", "grade_level", "is_reply", "parent_id", "author_hash",
                "text_original", "text_clean", "like_count", "published_at", "n_words", "has_question",
                "code_switching", "dialect_marker", "sentiment_silver", "category_silver"]
release = df[[c for c in release_cols if c in df]].copy()
if LABEL_SOURCE == "gold":
    release = release.merge(gold[["comment_id", "sentiment_gold"]], on="comment_id", how="left")
release.to_csv(OUT_DIR / "EDUARABIA_v2_release.csv", index=False, encoding="utf-8-sig")
print(f"Release file: {len(release):,} rows | figures in {FIG_DIR}/ | tables in {TAB_DIR}/")
print("Note: YouTube ToS — when publishing, share comment IDs + labels; text may be re-hydrated via the API.")
