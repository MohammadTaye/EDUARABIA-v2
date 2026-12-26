"""Reproduce the human-label benchmark of EDUARABIA v2 (Tables 8-10, McNemar table, learning curve, Figure 5).

Usage
-----
    python scripts/run_benchmark.py --texts data/texts.csv --out results/

`data/texts.csv` (columns: comment_id, text_original) is created by `scripts/hydrate_comments.py`.
Comments deleted from YouTube since collection cannot be rehydrated; the script reports how many are missing
and runs on the rest, so numbers can differ slightly from the paper.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eduarabia import LABELS, lexicon_label, normalize  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42


def tfidf():
    return make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                      TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True))


class Lexicon:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.array([lexicon_label(t) for t in X])


class XGBText:
    def __init__(self):
        from xgboost import XGBClassifier
        self.vec = tfidf()
        self.clf = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.9, colsample_bytree=0.5,
                                 tree_method="hist", eval_metric="mlogloss", random_state=SEED, n_jobs=2)

    def fit(self, X, y):
        from sklearn.utils.class_weight import compute_sample_weight
        yi = np.array([LABELS.index(v) for v in y])
        self.clf.fit(self.vec.fit_transform(X), yi, sample_weight=compute_sample_weight("balanced", yi))
        return self

    def predict(self, X):
        return np.array(LABELS)[self.clf.predict(self.vec.transform(X))]


def models(xgb=True):
    m = {"Majority class": make_pipeline(tfidf(), DummyClassifier(strategy="most_frequent")),
         "Lexicon": Lexicon(),
         "Complement NB": make_pipeline(tfidf(), ComplementNB(alpha=0.3)),
         "Logistic Regression": make_pipeline(tfidf(), LogisticRegression(C=4, max_iter=3000, class_weight="balanced",
                                                                          random_state=SEED)),
         "Linear SVM": make_pipeline(tfidf(), LinearSVC(C=0.5, class_weight="balanced", random_state=SEED))}
    if xgb:
        try:
            m["XGBoost"] = XGBText()
        except ImportError:
            print("xgboost not installed: skipping XGBoost")
    return m


def macro(a, b):
    return f1_score(a, b, labels=LABELS, average="macro", zero_division=0)


def scores(y, p):
    f = f1_score(y, p, labels=LABELS, average=None, zero_division=0)
    return {"accuracy": accuracy_score(y, p), "macro_f1": macro(y, p), **{f"f1_{l}": v for l, v in zip(LABELS, f)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--texts", default=str(ROOT / "data" / "texts.csv"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--no-xgb", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = Path(a.data)

    gold = pd.read_csv(D / "gold_test_500.csv")
    train = pd.read_csv(D / "train_human_2282.csv")
    aux = pd.read_csv(D / "auxiliary_labels_NOT_GOLD.csv")
    texts = pd.read_csv(a.texts)[["comment_id", "text_original"]]

    # inter-annotator agreement on the gold set
    k = cohen_kappa_score(gold.sentiment_annotator_1, gold.sentiment_annotator_2)
    print(f"Gold set: raw agreement {gold.annotators_agree.mean():.3f}, Cohen's kappa {k:.3f}, "
          f"adjudicated {int(gold.adjudicated.sum())}")

    def prep(df):
        n0 = len(df)
        df = df.merge(texts, on="comment_id", how="inner").merge(aux, on="comment_id", how="left")
        if len(df) < n0:
            print(f"  {n0 - len(df)} of {n0} comments have no text (deleted on YouTube?) and are skipped")
        df["text"] = df.text_original.map(normalize)
        df["video"] = df.video_title.astype(str)
        return df.reset_index(drop=True)

    tr, te = prep(train), prep(gold)
    y = te.label.values
    agree = te.annotators_agree.astype(bool).values
    rng = np.random.default_rng(SEED)
    BI = [rng.integers(0, len(te), len(te)) for _ in range(1000)]

    def ci(p):
        v = [macro(y[i], p[i]) for i in BI]
        return np.percentile(v, 2.5), np.percentile(v, 97.5)

    # ---- Table 8: main benchmark ----
    preds, rows = {}, []
    for name, m in models(not a.no_xgb).items():
        p = m.fit(tr.text.values, tr.label.values).predict(te.text.values)
        preds[name] = p
        lo, hi = ci(p)
        rows.append({"model": name, **scores(y, p), "macro_f1_lo": lo, "macro_f1_hi": hi,
                     "macro_f1_agreed": macro(y[agree], p[agree])})
    t8 = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).round(3)
    t8.to_csv(out / "T8_benchmark_human_train.csv", index=False)
    print("\nTable 8\n", t8.to_string(index=False))

    # ---- exact McNemar + Holm ----
    def mcn(p1, p2):
        r1, r2 = p1 == y, p2 == y
        n01, n10 = int((r1 & ~r2).sum()), int((~r1 & r2).sum())
        return n01, n10, (stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)

    names = [m for m in t8.model if m != "Majority class"]
    mc = pd.DataFrame([{"A": x, "B": z, **dict(zip(["only_A", "only_B", "p"], mcn(preds[x], preds[z])))}
                       for i, x in enumerate(names) for z in names[i + 1:]])
    o = np.argsort(mc.p.values)
    adj = np.maximum.accumulate(np.minimum(1, (len(mc) - np.arange(len(mc))) * mc.p.values[o]))
    mc.loc[mc.index[o], "p_holm"] = adj
    mc.round(4).to_csv(out / "T_mcnemar_human_train.csv", index=False)
    print("\nMcNemar\n", mc.round(4).to_string(index=False))

    # ---- Table 9: label-quality ablation ----
    vid_disjoint = ~tr.video.isin(set(te.video))
    settings = [("Human labels", tr, "label"),
                ("AI-assisted labels, same texts", tr, "label_ai_v2"),
                ("First-pass labels, same texts", tr, "label_first_pass"),
                ("Human, annotator A only", tr[tr.source == "annotator_A_screened"], "label"),
                ("Human, batch B agreed only", tr[tr.source == "batchB_two_annotators_agree"], "label"),
                ("Human, video-disjoint", tr[vid_disjoint], "label")]
    rows = []
    for s, dd, col in settings:
        dd = dd[dd[col].isin(LABELS)]
        for n in ["Logistic Regression", "Linear SVM", "Complement NB"]:
            p = models(False)[n].fit(dd.text.values, dd[col].values).predict(te.text.values)
            rows.append({"setting": s, "n_train": len(dd), "model": n, "macro_f1": macro(y, p)})
    t9 = pd.DataFrame(rows).round(3)
    t9.to_csv(out / "T9_training_label_ablation.csv", index=False)
    print("\nTable 9\n", t9.pivot_table(index="setting", columns="model", values="macro_f1", sort=False).to_string())
    print("AI-assisted vs human label agreement on training texts: %.3f" % (tr.label == tr.label_ai_v2).mean())

    # ---- Table 10: leave-one-subject-out ----
    rows = []
    for s in sorted(te.subject.unique()):
        trs = tr[tr.subject != s]
        msk = te.subject.values == s
        r = {"held_out_subject": s, "n_test": int(msk.sum()), "n_train_unseen": len(trs)}
        for n in ["Logistic Regression", "Linear SVM"]:
            pu = models(False)[n].fit(trs.text.values, trs.label.values).predict(te.text.values[msk])
            r[n + " unseen"] = macro(y[msk], pu)
            r[n + " seen"] = macro(y[msk], preds[n][msk])
        rows.append(r)
    t10 = pd.DataFrame(rows).round(3)
    t10.to_csv(out / "T10_cross_subject_human_train.csv", index=False)
    print("\nTable 10\n", t10.to_string(index=False))

    # ---- learning curve + Figure 5 ----
    lc = []
    for frac in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
        for rep in range(5):
            sub = tr.sample(frac=frac, random_state=SEED + rep)
            for n in ["Logistic Regression", "Linear SVM"]:
                p = models(False)[n].fit(sub.text.values, sub.label.values).predict(te.text.values)
                lc.append({"train_size": len(sub), "model": n, "macro_f1": macro(y, p)})
            if frac == 1.0:
                break
    lc = pd.DataFrame(lc)
    lc.to_csv(out / "T_learning_curve_human.csv", index=False)
    g = lc.groupby(["model", "train_size"]).macro_f1.agg(["mean", "std"]).reset_index().fillna({"std": 0})
    print("\nLearning curve\n", g.round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    cols = {"Logistic Regression": "#1f5fa8", "Linear SVM": "#c8611b"}
    mk = {"Logistic Regression": "o", "Linear SVM": "s"}
    lex_f1 = float(t8.loc[t8.model == "Lexicon", "macro_f1"].iloc[0])
    fig, ax = plt.subplots(figsize=(6.0, 3.4), layout="constrained")
    for m, dd in g.groupby("model"):
        ax.plot(dd.train_size, dd["mean"], marker=mk[m], ms=4, lw=1.6, color=cols[m])
        ax.fill_between(dd.train_size, dd["mean"] - dd["std"], dd["mean"] + dd["std"], color=cols[m], alpha=0.15, lw=0)
        ai = t9[(t9.setting.str.startswith("AI-assisted")) & (t9.model == m)].macro_f1.iloc[0]
        ax.plot([len(tr)], [ai], marker="D", ms=6, mfc="white", mec=cols[m], mew=1.4, ls="none")
    ax.axhline(lex_f1, ls="--", lw=1, color="#6B6B6B")
    ax.text(240, lex_f1 + 0.004, "Keyword lexicon (no training)", fontsize=8, color="#6B6B6B", va="bottom")
    ax.legend(handles=[Line2D([], [], color=cols["Logistic Regression"], marker="o", ms=4, label="Logistic Regression, human labels"),
                       Line2D([], [], color=cols["Linear SVM"], marker="s", ms=4, label="Linear SVM, human labels"),
                       Line2D([], [], color="#555555", marker="D", ms=5, mfc="white", ls="none", label="Same model, AI-assisted labels")],
              loc="lower right", fontsize=8, frameon=False)
    ax.set_xlabel("Human-labelled training comments")
    ax.set_ylabel(f"Macro-F1 on gold test set (n = {len(te)})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "fig5_learning_curve_human.png", dpi=300)
    plt.close(fig)

    best = t8.iloc[0].model
    print(f"\nBest model: {best}\n", classification_report(y, preds[best], digits=3))
    pd.DataFrame({"comment_id": te.comment_id, "label": y, **{f"pred_{k}": v for k, v in preds.items()}}).to_csv(
        out / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main()
