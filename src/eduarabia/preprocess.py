"""Arabic text normalisation and the negation-aware keyword lexicon used in EDUARABIA v2.

The lexicon produces the *silver* labels used for corpus-level description only.
It is also evaluated as a baseline on the gold test set (Table 8 of the paper).
"""
import re
import unicodedata

LABELS = ["negative", "neutral", "positive"]

AR_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")


def normalize(text, max_repeat=2):
    """Remove URLs, mentions, timestamps and diacritics; unify alef/ya/ta-marbuta forms; cap letter repeats."""
    t = str(text)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"@\S+", " ", t)
    t = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", t)
    t = unicodedata.normalize("NFKC", t)
    t = AR_DIAC.sub("", t).replace("\u0640", "")
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"(.)\1{%d,}" % max_repeat, r"\1" * max_repeat, t)
    t = re.sub(r"[^\w\s\u0600-\u06FF?؟!]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


POSITIVE = ["شكرا", "شكر", "جزاك", "جزاكم", "بارك الله", "مشكور", "يعطيك العافيه", "رايع", "ممتاز", "جميل", "عظيم",
            "مبدع", "افضل", "احسن", "الله يحفظك", "الله يسعدك", "تسلم", "حبيت", "احب", "فهمت", "وضح", "واضح", "سهل",
            "مفيد", "استفدت", "ابداع", "روعه", "اسطوره", "عاش", "برافو", "حلو", "تحفه", "متميز", "اخيرا فهمت",
            "ربنا يكرمك", "وفقك الله", "الله يجزيك"]
NEGATIVE = ["ما فهمت", "مافهمت", "مش فاهم", "مو فاهم", "مش فاهمه", "لم افهم", "ما وضح", "مش واضح", "غير واضح", "صعب",
            "معقد", "ممل", "سيء", "سيي", "زفت", "غلط", "خطا", "مشكله", "للاسف", "ضعيف", "سريع جدا", "مش مفهوم",
            "مش حلو", "تعبت", "زهقت", "ملل", "الصوت واطي", "الصوت مش", "ما استفدت", "مضيعه", "فاشل", "تشتت", "لخبط",
            "كرهت"]
NEGATORS = r"(?:مش|مو|ما|لا|ليس|مب|موش|ماهو)\s+"


def lexicon_label(normalized_text):
    """Negation-aware keyword vote on *normalised* text: negative / neutral / positive."""
    t = f" {normalized_text} "
    n = sum(w in t for w in NEGATIVE)
    p = 0
    for w in POSITIVE:
        if w in t:
            if re.search(NEGATORS + re.escape(w), t):
                n += 1
            else:
                p += 1
    return "negative" if n > p else "positive" if p > n else "neutral"
