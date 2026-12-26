# %% [markdown]
# # EDUARABIA v2 — Expanded Data Collector
# ## جامع البيانات الموسّع لتعليقات يوتيوب التعليمية العربية
#
# This notebook builds the **v2 corpus** of EDUARABIA. Compared with v1 (14 videos, mostly AI / general education) it:
#
# 1. **Covers multiple school subjects** — Mathematics, Computer Science, Chemistry, Arabic Grammar, Physics (seed videos from the curated list), plus optional Biology, English, Islamic Studies, Medicine.
# 2. **Expands cheaply through teacher channels** — every seed video's channel is scanned via its *uploads playlist* (1 quota unit per 50 videos instead of 100 units per search).
# 3. **Adds keyword search per subject and per country** — to cover more dialects (Egypt, Gulf, Levant, Iraq, Maghreb, Sudan).
# 4. **Collects all replies**, not only the 5 replies embedded in each thread.
# 5. **Is resumable** — every video is cached on disk, so you can run it over several days within the free 10,000-unit daily quota.
# 6. **Records rich metadata** — subject, grade level, country query, channel, views, likes, duration, publish date.
# 7. **Cleans, de-duplicates, anonymises and extracts features** — Arabic ratio, normalisation, dialect markers, code-switching, emojis, questions, spam.
# 8. **Exports a stratified annotation sample** for human labelling (needed for valid results in the paper).
#
# **Run order:** cells 1 → 9 top to bottom. If the quota runs out, just re-run the next day — finished videos are skipped.

# %%
# ============================================================
# 1) INSTALL — تثبيت المكتبات (Colab already has most of them)
# ============================================================
# !pip install -q google-api-python-client pandas tqdm openpyxl

# %%
# ============================================================
# 2) CONFIGURATION — الإعدادات
# ============================================================
import os, re, json, time, hashlib, unicodedata, random, logging
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

# ---------- API key --------------------------------------------------------
# NEVER paste the key into the code. The old notebook exposed a key — revoke it in
# Google Cloud Console > APIs & Services > Credentials, and create a new one.
# In Colab: click the 🔑 "Secrets" icon on the left, add a secret named YOUTUBE_API_KEY.
def load_api_key():
    try:
        from google.colab import userdata          # Colab secrets
        return userdata.get("YOUTUBE_API_KEY")
    except Exception:
        pass
    if os.environ.get("YOUTUBE_API_KEY"):          # local env variable
        return os.environ["YOUTUBE_API_KEY"]
    from getpass import getpass                    # last resort: hidden prompt
    return getpass("YouTube API key: ")

# ---------- Output folders -------------------------------------------------
BASE_DIR   = Path("eduarabia_v2")
RAW_DIR    = BASE_DIR / "raw_comments"   # one .jsonl per video (resume cache)
META_DIR   = BASE_DIR / "metadata"
OUT_DIR    = BASE_DIR / "output"
for d in (RAW_DIR, META_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------- Quota & limits -------------------------------------------------
DAILY_QUOTA            = 10_000   # default free quota per project per day
QUOTA_SAFETY_MARGIN    = 300      # stop before hitting the hard limit
MAX_COMMENTS_PER_VIDEO = 3_000    # top-level + replies; caps very viral videos
FETCH_ALL_REPLIES      = True     # comments.list for threads with >5 replies
MIN_VIDEO_COMMENTS     = 20       # skip videos with fewer public comments
MAX_VIDEOS_PER_CHANNEL = 12       # diversity: avoid one teacher dominating
MAX_VIDEOS_PER_SUBJECT = 80       # balance subjects
CHANNEL_SCAN_DEPTH     = 150      # how many recent uploads to inspect per channel
SEARCH_PAGES_PER_QUERY = 1        # each page = 100 quota units (expensive!)
ACCEPT_SHORTS          = True     # Shorts have few comments but add variety
REQUEST_SLEEP          = 0.15     # seconds between calls
RANDOM_SEED            = 42
random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)

# Salt for anonymising author IDs. Keep it secret and constant across runs so the
# same author maps to the same hash (lets you study repeat commenters without IDs).
ANON_SALT = os.environ.get("EDUARABIA_SALT", "change-this-salt-once")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.FileHandler(BASE_DIR / "collection.log", encoding="utf-8"),
                              logging.StreamHandler()])
log = logging.getLogger("eduarabia")

# %%
# ============================================================
# 3) SUBJECTS, SEED VIDEOS & SEARCH QUERIES — المواد والفيديوهات الأساسية
# ============================================================
# Seed videos come from the curated list (5 subjects x 5 videos) + the 14 v1 videos.
# 'title_keywords' are used to verify the subject of videos found via channel expansion.

SUBJECTS = {
    "Mathematics": {
        "seeds": ["eCvNMR_rdjM", "7S3uFXJemT8", "glYHeVprV3g", "HMeBGxz5MZU", "NpZ493hrhqA"],
        "queries": ["شرح رياضيات", "درس جبر", "شرح الهندسة الفراغية", "تفاضل وتكامل شرح",
                    "رياضيات توجيهي", "رياضيات ثانوية عامة", "الأعداد الجذرية"],
        "title_keywords": ["رياضيات", "رياضة", "جبر", "هندسة", "تفاضل", "تكامل", "معادل", "اعداد",
                           "أعداد", "دوال", "الدالة", "احصاء", "إحصاء", "مثلثات", "math", "factorisation",
                           "nombres", "حاسبة"],
    },
    "Computer_Science": {
        "seeds": ["9ndH9Qo05F4", "baLMODtYFog", "dAPtZkBVFF0", "TOgC7GYA5bE", "2mySUIR9k20"],
        "queries": ["تعلم البرمجة للمبتدئين", "شرح بايثون", "cs50 بالعربي", "شرح هياكل البيانات",
                    "شرح خوارزميات", "تعلم جافا سكريبت", "مقدمة في علوم الحاسب"],
        "title_keywords": ["برمجة", "البرمجه", "بايثون", "python", "جافا", "java", "خوارزم", "حاسب",
                           "حاسوب", "كمبيوتر", "cs50", "كود", "code", "html", "css", "sql", "داتا",
                           "بيانات", "مبرمج", "سي شارب", "c++"],
    },
    "Chemistry": {
        "seeds": ["A6z9gPRdfKk", "rQY-3Kif-2w", "KQxWBTtn75w", "rbTGy0lBJSs", "7ZzgYlDYeKQ"],
        "queries": ["شرح كيمياء", "كيمياء عضوية شرح", "الكيمياء ثانوية عامة", "كيمياء السادس العلمي",
                    "الجدول الدوري شرح", "موازنة المعادلات الكيميائية"],
        "title_keywords": ["كيمياء", "كيميا", "chemistry", "تفاعل", "عناصر", "الجدول الدوري",
                           "عضوية", "محاليل", "مول", "ذرة", "أكسدة", "اكسدة"],
    },
    "Arabic_Grammar": {
        "seeds": ["kFOTFRnoWwM", "OIoSxUp2Dhc", "gj03qR69mHw", "dnbdjBGANW8", "S-UilU5ZSl0"],
        "queries": ["شرح النحو", "الإعراب من الصفر", "قواعد اللغة العربية", "البلاغة شرح",
                    "مراجعة نحو", "الصرف شرح"],
        "title_keywords": ["نحو", "النحو", "إعراب", "اعراب", "لغة عربية", "اللغة العربية", "بلاغة",
                           "صرف", "إملاء", "املاء", "قواعد", "عربي", "الجمل", "فاعل", "مبتدأ"],
    },
    "Physics": {
        "seeds": ["gQe-DV-AqCw", "gPJhjnnBNAs", "MOEwXtL2DQ4", "warziWgTW-M", "DLaQgeVyoPY"],
        "queries": ["شرح فيزياء", "فيزياء ثالثة ثانوي", "قوانين نيوتن شرح", "الكهرباء فيزياء شرح",
                    "فيزياء توجيهي", "فيزياء الكم مبسطة"],
        "title_keywords": ["فيزياء", "فيزيا", "physics", "نيوتن", "حركة", "قوة", "طاقة", "تيار",
                           "كهرب", "مغناطيس", "موجات", "ضوء", "نسبية", "كم ", "الكم", "جاذبية", "المادة"],
    },
    # ---- v1 corpus (AI / general education) — kept so v2 is a superset of v1 ----
    "AI_General": {
        "seeds": ["0I9qt2YQlvM", "j02OZRjf2d8", "YwiM0KlzIe8", "Rp5VnXnWMLk", "hKTHHSXih-M",
                  "DSy09p9dnGQ", "T90ggeUTqzg", "TVpbKtjgJe4", "YMXUxKDziaA", "FaaM6uVbuJM",
                  "77IK9T45kiU", "0rgISULLrY4", "kDcTZ8G81aE", "VnfpX8jINOQ"],
        "queries": ["شرح الذكاء الاصطناعي", "تعلم الآلة بالعربي", "تعلم الإنجليزية للمبتدئين"],
        "title_keywords": ["ذكاء اصطناعي", "الذكاء الاصطناعي", "تعلم الآلة", "تعلم الاله", "ai",
                           "machine learning", "chatgpt", "تقنية", "تكنولوجيا"],
    },
    # ---- Optional extra subjects (no seeds; discovered via search) -------------
    # They test the paper's hypothesis that sentiment patterns differ by domain.
    "Biology": {
        "seeds": [],
        "queries": ["شرح أحياء", "الأحياء ثانوية عامة", "شرح الخلية", "الوراثة شرح"],
        "title_keywords": ["أحياء", "احياء", "biology", "خلية", "الخلية", "وراثة", "جينات", "dna",
                           "بيولوجي", "تشريح"],
    },
    "English_Language": {
        "seeds": [],
        "queries": ["تعلم اللغة الإنجليزية", "قواعد اللغة الانجليزية شرح", "انجليزي توجيهي"],
        "title_keywords": ["انجليزي", "إنجليزي", "الانجليزية", "الإنجليزية", "english", "grammar",
                           "ielts", "toefl"],
    },
    "Islamic_Studies": {
        "seeds": [],
        "queries": ["شرح التجويد", "دروس فقه للمبتدئين", "شرح التربية الإسلامية"],
        "title_keywords": ["تجويد", "فقه", "تفسير", "حديث", "إسلامية", "اسلامية", "عقيدة", "سيرة"],
    },
    "Medicine": {
        "seeds": [],
        "queries": ["شرح تشريح طب", "محاضرات طب بالعربي", "شرح فسيولوجيا"],
        "title_keywords": ["طب", "تشريح", "فسيولوجي", "باثولوجي", "صيدلة", "تمريض", "anatomy"],
    },
}

# Switch subjects on/off here (e.g. disable the optional ones to save quota).
ACTIVE_SUBJECTS = ["Mathematics", "Computer_Science", "Chemistry", "Arabic_Grammar", "Physics",
                   "AI_General", "Biology", "English_Language", "Islamic_Studies", "Medicine"]

# Countries used as regionCode in searches -> broader dialect coverage.
REGIONS = {"EG": "Egypt", "SA": "Saudi Arabia", "JO": "Jordan", "IQ": "Iraq", "MA": "Morocco",
           "DZ": "Algeria", "SD": "Sudan", "AE": "UAE", "SY": "Syria", "LB": "Lebanon",
           "KW": "Kuwait", "PS": "Palestine", "TN": "Tunisia", "LY": "Libya", "YE": "Yemen"}

# Grade-level inference from titles (useful extra variable for analysis).
GRADE_PATTERNS = [
    ("Primary",    r"ابتدائي|الابتدائية|ابتدائى|الصف (الأول|الثاني|الثالث|الرابع|الخامس|السادس) الابتدائي"),
    ("Preparatory",r"إعدادي|اعدادي|إعدادى|اعدادى|متوسط|المتوسط|الصف (السابع|الثامن|التاسع)|تاسع|ثالثة إعدادي|تانية إعدادي"),
    ("Secondary",  r"ثانوي|ثانوى|الثانوية|توجيهي|بكالوريا|باكالوريا|السادس العلمي|الصف (العاشر|الحادي عشر|الثاني عشر)|عاشر|bac"),
    ("University", r"جامعة|جامعي|الجامعة|كلية|محاضرة جامعية|ماجستير|university"),
]
def infer_grade(text: str) -> str:
    """Return the first matching grade level in the title/description, else 'Unspecified'."""
    for label, pat in GRADE_PATTERNS:
        if re.search(pat, text or "", flags=re.IGNORECASE):
            return label
    return "Unspecified"

print("Subjects:", len(ACTIVE_SUBJECTS), "| seed videos:",
      sum(len(SUBJECTS[s]["seeds"]) for s in ACTIVE_SUBJECTS))

# %%
# ============================================================
# 4) API CLIENT, QUOTA TRACKING & SAFE CALLS — الاتصال وحساب الحصة
# ============================================================
# YouTube Data API v3 costs (units): search.list=100, everything else used here=1.
COST = {"search": 100, "videos": 1, "channels": 1, "playlistItems": 1,
        "commentThreads": 1, "comments": 1}

class QuotaExceeded(Exception):
    """Raised when our local budget or Google's daily quota is exhausted."""

class Quota:
    """Tracks units spent today and persists them so restarts on the same day are safe."""
    def __init__(self, path=META_DIR / "quota.json"):
        self.path = path
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")  # quota resets at midnight Pacific; UTC is a safe approximation
        data = json.loads(path.read_text()) if path.exists() else {}
        self.used = data.get("used", 0) if data.get("date") == today else 0
        self.date = today
    def spend(self, kind):
        cost = COST[kind]
        if self.used + cost > DAILY_QUOTA - QUOTA_SAFETY_MARGIN:
            raise QuotaExceeded(f"Local budget reached ({self.used} units used today).")
        self.used += cost
        self.path.write_text(json.dumps({"date": self.date, "used": self.used}))
    def __repr__(self):
        return f"<Quota {self.used}/{DAILY_QUOTA} units on {self.date}>"

def build_client(api_key):
    from googleapiclient.discovery import build
    return build("youtube", "v3", developerKey=api_key, cache_discovery=False)

def api_call(quota, kind, request_fn, max_retries=4):
    """
    Execute one API request with quota accounting and exponential back-off.
    request_fn: zero-arg function returning a googleapiclient request object.
    Returns the response dict, or None for non-retryable errors (e.g. comments disabled).
    """
    for attempt in range(max_retries):
        quota.spend(kind)
        try:
            resp = request_fn().execute()
            time.sleep(REQUEST_SLEEP)
            return resp
        except Exception as e:                       # HttpError or network error
            msg = str(e)
            if "quotaExceeded" in msg or "dailyLimitExceeded" in msg:
                raise QuotaExceeded("Google reports the daily quota is exhausted.")
            if any(k in msg for k in ("commentsDisabled", "videoNotFound", "forbidden",
                                      "playlistNotFound", "channelNotFound", "processingFailure")):
                log.warning(f"{kind}: non-retryable -> {msg[:120]}")
                return None
            wait = 2 ** attempt + random.random()
            log.warning(f"{kind}: error (attempt {attempt+1}) -> {msg[:120]} | retry in {wait:.1f}s")
            time.sleep(wait)
    return None

# %%
# ============================================================
# 5) VIDEO DISCOVERY — اكتشاف الفيديوهات
# ============================================================
ISO_DUR = re.compile(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")
def iso_to_seconds(d):
    """'PT1H24M47S' -> 5087"""
    m = ISO_DUR.fullmatch(d or "")
    if not m:
        return 0
    dd, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return dd * 86400 + h * 3600 + mi * 60 + s

def arabic_ratio(text):
    """Share of letters that are Arabic script (0..1)."""
    letters = [c for c in str(text) if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "؀" <= c <= "ۿ" or "ݐ" <= c <= "ݿ"
               or "ࢠ" <= c <= "ࣿ" or "ﭐ" <= c <= "﻿") / len(letters)

def match_subject(title, description=""):
    """Return the subject whose keywords best match the title (+ first 300 chars of description)."""
    text = f"{title} {description[:300]}".lower()
    scores = {s: sum(1 for k in SUBJECTS[s]["title_keywords"] if k.lower() in text)
              for s in ACTIVE_SUBJECTS}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None

def fetch_video_details(yt, quota, video_ids):
    """videos.list in batches of 50 (1 unit per batch). Returns {video_id: metadata dict}."""
    out = {}
    ids = list(dict.fromkeys(video_ids))
    for i in range(0, len(ids), 50):
        batch = ids[i:i + 50]
        resp = api_call(quota, "videos", lambda: yt.videos().list(
            part="snippet,statistics,contentDetails,status", id=",".join(batch), maxResults=50))
        for it in (resp or {}).get("items", []):
            sn, st, cd = it.get("snippet", {}), it.get("statistics", {}), it.get("contentDetails", {})
            out[it["id"]] = {
                "video_id": it["id"],
                "title": sn.get("title", ""),
                "description": sn.get("description", "")[:1000],
                "channel_id": sn.get("channelId", ""),
                "channel_title": sn.get("channelTitle", ""),
                "published_at": sn.get("publishedAt", ""),
                "default_audio_language": sn.get("defaultAudioLanguage", ""),
                "tags": "|".join(sn.get("tags", [])[:20]),
                "duration_sec": iso_to_seconds(cd.get("duration", "")),
                "view_count": int(st.get("viewCount", 0) or 0),
                "like_count": int(st.get("likeCount", 0) or 0),
                "comment_count": int(st.get("commentCount", 0) or 0),  # missing => comments disabled
                "comments_enabled": "commentCount" in st,
                "made_for_kids": it.get("status", {}).get("madeForKids", False),
            }
    return out

def channel_uploads(yt, quota, channel_id, depth=CHANNEL_SCAN_DEPTH):
    """Cheap expansion: list a channel's recent uploads (1 unit per 50 videos)."""
    resp = api_call(quota, "channels", lambda: yt.channels().list(part="contentDetails", id=channel_id))
    items = (resp or {}).get("items", [])
    if not items:
        return []
    uploads = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
    vids, token = [], None
    while len(vids) < depth:
        resp = api_call(quota, "playlistItems", lambda: yt.playlistItems().list(
            part="contentDetails", playlistId=uploads, maxResults=50, pageToken=token))
        if not resp:
            break
        vids += [it["contentDetails"]["videoId"] for it in resp.get("items", [])]
        token = resp.get("nextPageToken")
        if not token:
            break
    return vids[:depth]

def search_videos(yt, quota, query, region, pages=SEARCH_PAGES_PER_QUERY):
    """Keyword search (100 units per page!). Returns list of video IDs."""
    vids, token = [], None
    for _ in range(pages):
        resp = api_call(quota, "search", lambda: yt.search().list(
            part="id", q=query, type="video", maxResults=50, relevanceLanguage="ar",
            regionCode=region, order="relevance", pageToken=token))
        if not resp:
            break
        vids += [it["id"]["videoId"] for it in resp.get("items", []) if it["id"].get("videoId")]
        token = resp.get("nextPageToken")
        if not token:
            break
    return vids

def discover_videos(yt, quota, use_search=True, use_channels=True):
    """
    Build the candidate video table. Strategy (cheapest first):
      A. seed videos                         (source='seed')
      B. uploads of each seed channel         (source='channel')
      C. keyword search per subject x region  (source='search')
    Then apply quality / diversity filters.
    """
    cand = {}  # video_id -> dict(subject, source, region)
    for s in ACTIVE_SUBJECTS:
        for v in SUBJECTS[s]["seeds"]:
            cand[v] = {"subject": s, "source": "seed", "query_region": ""}

    seed_meta = fetch_video_details(yt, quota, list(cand))
    log.info(f"Seeds: {len(seed_meta)}/{len(cand)} available")

    # --- B. channel expansion ---------------------------------------------
    if use_channels:
        seen_channels = set()
        for vid, m in seed_meta.items():
            ch = m["channel_id"]
            if ch in seen_channels:
                continue
            seen_channels.add(ch)
            try:
                for v in channel_uploads(yt, quota, ch):
                    cand.setdefault(v, {"subject": cand[vid]["subject"], "source": "channel",
                                        "query_region": ""})
            except QuotaExceeded:
                log.warning("Quota reached during channel expansion; continuing with what we have.")
                break
        log.info(f"After channel expansion: {len(cand)} candidates")

    # --- C. keyword search (round-robin over subjects so all get coverage) --
    if use_search:
        jobs = []
        for s in ACTIVE_SUBJECTS:
            regions = random.sample(list(REGIONS), k=min(3, len(REGIONS)))
            for q in SUBJECTS[s]["queries"]:
                jobs.append((s, q, regions[len(jobs) % len(regions)]))
        random.shuffle(jobs)
        done_path = META_DIR / "searches_done.json"
        done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
        for s, q, r in jobs:
            key = f"{s}|{q}|{r}"
            if key in done:
                continue
            try:
                for v in search_videos(yt, quota, q, r):
                    cand.setdefault(v, {"subject": s, "source": "search", "query_region": r})
                done.add(key)
                done_path.write_text(json.dumps(sorted(done), ensure_ascii=False))
            except QuotaExceeded:
                log.warning("Quota reached during search; stopping discovery.")
                break
        log.info(f"After search: {len(cand)} candidates")

    # --- metadata for all candidates --------------------------------------
    meta = fetch_video_details(yt, quota, list(cand))
    rows = []
    for vid, m in meta.items():
        c = cand[vid]
        detected = match_subject(m["title"], m["description"])
        # Subject assignment rules:
        #  seed   -> trust the curated subject
        #  search -> trust the query subject (title check is reported, not enforced)
        #  channel-> keep only if the title matches some subject; prefer the detected one
        if c["source"] == "channel":
            if detected is None:
                continue                        # off-topic upload (vlog, ad, announcement...)
            subject, subj_src = detected, "title_keywords"
        else:
            subject, subj_src = c["subject"], c["source"]
        rows.append({**m, "subject": subject, "subject_source": subj_src, "source": c["source"],
                     "query_region": c["query_region"],
                     "grade_level": infer_grade(m["title"] + " " + m["description"][:300]),
                     "title_arabic_ratio": round(arabic_ratio(m["title"]), 3),
                     "is_short": m["duration_sec"] <= 60,
                     "in_v1": subject == "AI_General" and c["source"] == "seed"})
    videos = pd.DataFrame(rows)
    if videos.empty:
        return videos

    # --- filters -----------------------------------------------------------
    n0 = len(videos)
    videos = videos[videos["comments_enabled"] & ~videos["made_for_kids"]]
    videos = videos[(videos["comment_count"] >= MIN_VIDEO_COMMENTS) | (videos["source"] == "seed")]
    videos = videos[(videos["title_arabic_ratio"] >= 0.3) | (videos["source"] == "seed")]
    if not ACCEPT_SHORTS:
        videos = videos[~videos["is_short"] | (videos["source"] == "seed")]
    # Diversity caps: seeds first, then most-commented
    videos = videos.assign(_seed=(videos["source"] == "seed").astype(int)) \
                   .sort_values(["_seed", "comment_count"], ascending=False)
    videos = videos.groupby("channel_id", group_keys=False).head(MAX_VIDEOS_PER_CHANNEL)
    videos = videos.groupby("subject", group_keys=False).head(MAX_VIDEOS_PER_SUBJECT)
    videos = videos.drop(columns="_seed").reset_index(drop=True)
    log.info(f"Video filter: {n0} -> {len(videos)} videos")
    return videos

# %%
# ============================================================
# 6) COMMENT COLLECTION (resumable) — جمع التعليقات والردود
# ============================================================
def anon(author_channel_id):
    """Salted SHA-256 → 12-char pseudonym. No names or channel IDs are stored."""
    if not author_channel_id:
        return ""
    return hashlib.sha256((ANON_SALT + author_channel_id).encode()).hexdigest()[:12]

def _row(c, video_id, is_reply, parent_id, reply_count=0):
    sn = c["snippet"]
    return {
        "comment_id": c["id"],
        "parent_id": parent_id,
        "is_reply": is_reply,
        "video_id": video_id,
        "author_hash": anon(sn.get("authorChannelId", {}).get("value", "")),
        "text_original": sn.get("textOriginal") or sn.get("textDisplay", ""),
        "like_count": sn.get("likeCount", 0),
        "reply_count": reply_count,
        "published_at": sn.get("publishedAt", ""),
        "updated_at": sn.get("updatedAt", ""),
    }

def fetch_all_replies(yt, quota, parent_id, video_id):
    """comments.list(parentId) – the thread object embeds at most 5 replies."""
    out, token = [], None
    while True:
        resp = api_call(quota, "comments", lambda: yt.comments().list(
            part="snippet", parentId=parent_id, maxResults=100, textFormat="plainText",
            pageToken=token))
        if not resp:
            break
        out += [_row(r, video_id, True, parent_id) for r in resp.get("items", [])]
        token = resp.get("nextPageToken")
        if not token:
            break
    return out

def collect_video(yt, quota, video_id, cap=MAX_COMMENTS_PER_VIDEO):
    """Collect top-level comments + replies for one video and cache them as JSONL."""
    path = RAW_DIR / f"{video_id}.jsonl"
    if path.exists():
        return "cached", sum(1 for _ in open(path, encoding="utf-8"))
    rows, token = [], None
    while len(rows) < cap:
        resp = api_call(quota, "commentThreads", lambda: yt.commentThreads().list(
            part="snippet,replies", videoId=video_id, maxResults=100, order="relevance",
            textFormat="plainText", pageToken=token))
        if resp is None:
            break
        for th in resp.get("items", []):
            top = th["snippet"]["topLevelComment"]
            n_rep = th["snippet"].get("totalReplyCount", 0)
            rows.append(_row(top, video_id, False, "", n_rep))
            embedded = th.get("replies", {}).get("comments", [])
            if FETCH_ALL_REPLIES and n_rep > len(embedded):
                rows += fetch_all_replies(yt, quota, top["id"], video_id)
            else:
                rows += [_row(r, video_id, True, top["id"]) for r in embedded]
        token = resp.get("nextPageToken")
        if not token:
            break
    # Write atomically: a partially collected video (quota hit mid-way) is not cached,
    # so it will be re-collected cleanly next time.
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows[:cap]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(path)
    return "new", len(rows[:cap])

def run_collection(yt, quota, videos):
    """Loop over videos, interleaving subjects so a quota stop still leaves a balanced corpus."""
    order = (videos.assign(_r=videos.groupby("subject").cumcount())
                   .sort_values(["_r", "subject"]).drop(columns="_r"))
    stats = Counter()
    for i, row in enumerate(order.itertuples(), 1):
        try:
            status, n = collect_video(yt, quota, row.video_id)
            stats[status] += 1
            log.info(f"[{i}/{len(order)}] {row.subject:<17} {row.video_id} {status:6} {n:5d} comments | {quota}")
        except QuotaExceeded as e:
            log.warning(f"STOP: {e}  -> re-run tomorrow; finished videos are cached.")
            break
    return stats

# %%
# ============================================================
# 7) RUN DISCOVERY + COLLECTION — التشغيل
# ============================================================
# Re-running is safe: the video list is cached, and so is every finished video.
VIDEOS_CSV = META_DIR / "videos.csv"

if __name__ == "__main__" and not os.environ.get("EDUARABIA_TEST"):
    yt = build_client(load_api_key())
    quota = Quota()
    print(quota)
    if VIDEOS_CSV.exists():
        videos = pd.read_csv(VIDEOS_CSV)
        print(f"Loaded cached video list: {len(videos)} videos")
    else:
        videos = discover_videos(yt, quota, use_search=True, use_channels=True)
        videos.to_csv(VIDEOS_CSV, index=False, encoding="utf-8-sig")
    print(videos.groupby("subject").agg(videos=("video_id", "size"),
                                        channels=("channel_id", "nunique"),
                                        expected_comments=("comment_count", "sum")))
    stats = run_collection(yt, quota, videos)
    print(stats, quota)

# %%
# ============================================================
# 8) CLEANING, NORMALISATION, DE-DUPLICATION & FEATURES — التنظيف والخصائص
# ============================================================
AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL       = "ـ"
URL_RE        = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE    = re.compile(r"@\S+")
TIMESTAMP_RE  = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
EMOJI_RE      = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F02F]")
LATIN_RE      = re.compile(r"[A-Za-z]")
PHONE_RE      = re.compile(r"(?:\+?\d[\d\s-]{8,}\d)")

SPAM_PATTERNS = re.compile(
    r"اشترك (في|ب)قنات|اشتركو في قناتي|زوروا قناتي|تابعوني|واتس|واتساب|تليجرام|تيليجرام|telegram|whatsapp|"
    r"ربح المال|للتواصل|سكس|اباحي|subscribe to my|check my channel", re.IGNORECASE)

# Lightweight dialect markers (heuristic, NOT a classifier — report as "marker present").
DIALECT_MARKERS = {
    "Egyptian":  ["ازاي", "إزاي", "عايز", "عاوز", "كده", "كدا", "دلوقتي", "بتاع", "مش ", "اوي", "أوي",
                  "ليه", "خالص", "حضرتك", "يسطا", "بردو", "انهي", "فين"],
    "Gulf":      ["وش ", "ايش", "شلون", "يبغى", "ابغى", "أبغى", "وايد", "حيل", "زين", "مب ", "يالغالي",
                  "الحين", "عشان كذا", "كذا"],
    "Levantine": ["شو ", "هيك", "كتير", "منيح", "هلق", "هلأ", "بدي", "بدك", "ليش", "مشان", "هاد", "هاي"],
    "Iraqi":     ["شكو", "ماكو", "اكو", "هواية", "شلونك", "اريد", "گ", "چ", "هسه", "بعد شويه"],
    "Maghrebi":  ["بزاف", "واش", "ديال", "دابا", "مزيان", "نتا ", "علاش", "كيفاش", "بصح", "برشا", "ياسر"],
    "Sudanese":  ["شنو", "زول", "داير", "ياخ", "هسي", "ساي", "عديل"],
}

def normalize_arabic(text, max_repeat=2):
    """Same normalisation as described in the paper (Section 3.2, Step 2)."""
    t = str(text)
    t = URL_RE.sub(" ", t); t = MENTION_RE.sub(" ", t); t = TIMESTAMP_RE.sub(" ", t)
    t = unicodedata.normalize("NFKC", t)
    t = AR_DIACRITICS.sub("", t).replace(TATWEEL, "")
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"(.)\1{%d,}" % max_repeat, r"\1" * max_repeat, t)   # واااايد -> وايد (max 2)
    t = re.sub(r"[^\w\s؀-ۿ?؟!]", " ", t)                # keep letters, digits, ? ! ؟
    return re.sub(r"\s+", " ", t).strip()

def dialect_markers(text):
    t = f" {text} "
    hits = {d: sum(1 for m in ms if m in t) for d, ms in DIALECT_MARKERS.items()}
    best = max(hits, key=hits.get)
    return (best if hits[best] > 0 else "MSA_or_Unmarked"), sum(hits.values())

def extract_features(df):
    """Adds normalised text + descriptive features used in the paper's tables."""
    df = df.copy()
    raw = df["text_original"].fillna("").astype(str)
    df["text_clean"]       = raw.map(normalize_arabic)
    df["n_chars"]          = df["text_clean"].str.len()
    df["n_words"]          = df["text_clean"].str.split().str.len().fillna(0).astype(int)
    df["arabic_ratio"]     = raw.map(arabic_ratio).round(3)
    df["latin_chars"]      = raw.map(lambda s: len(LATIN_RE.findall(s)))
    df["code_switching"]   = (df["latin_chars"] >= 3) & (df["arabic_ratio"] >= 0.3)
    df["n_emojis"]         = raw.map(lambda s: len(EMOJI_RE.findall(s)))
    df["has_question"]     = raw.str.contains(r"[?؟]|^(كيف|ليش|ليه|لماذا|ازاي|إزاي|هل|متى|وين|فين|ماذا|شو|ايش|وش)\b",
                                              regex=True)
    df["has_url"]          = raw.str.contains(URL_RE)
    df["has_timestamp"]    = raw.str.contains(TIMESTAMP_RE)
    dm = df["text_clean"].map(dialect_markers)
    df["dialect_marker"]   = dm.str[0]
    df["n_dialect_markers"]= dm.str[1]
    df["is_spam"]          = raw.str.contains(SPAM_PATTERNS) | raw.str.contains(PHONE_RE)
    return df

def near_duplicate_mask(texts, groups, threshold=0.85):
    """
    Flags near-duplicates (cosine >= threshold on char 3-5 grams) *within the same video*
    — copy-paste spam and repeated 'first!' comments cluster inside a video.
    Returns a boolean Series (True = drop; the first occurrence is kept).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors
    drop = pd.Series(False, index=texts.index)
    for _, idx in texts.groupby(groups).groups.items():
        sub = texts.loc[idx]
        sub = sub[sub.str.len() >= 15]          # very short texts are handled by exact dedup
        if len(sub) < 2:
            continue
        X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1).fit_transform(sub)
        nn = NearestNeighbors(n_neighbors=min(5, len(sub)), metric="cosine").fit(X)
        dist, nbr = nn.kneighbors(X)
        pos = list(sub.index)
        for i, (ds, ns) in enumerate(zip(dist, nbr)):
            for d, j in zip(ds[1:], ns[1:]):
                if 1 - d >= threshold and j < i:   # a similar earlier comment exists
                    drop.loc[pos[i]] = True
                    break
    return drop

def build_dataset(videos, min_words=2, min_arabic=0.5):
    """Merge raw JSONL caches with video metadata, clean, filter and report every step."""
    frames = [pd.read_json(p, lines=True) for p in RAW_DIR.glob("*.jsonl") if p.stat().st_size > 0]
    if not frames:
        raise RuntimeError("No collected comments yet — run cell 7 first.")
    raw = pd.concat(frames, ignore_index=True).drop_duplicates("comment_id")
    meta_cols = ["video_id", "subject", "subject_source", "source", "grade_level", "query_region",
                 "channel_id", "channel_title", "title", "duration_sec", "view_count",
                 "published_at", "is_short", "in_v1"]
    vmeta = videos[meta_cols].rename(columns={"published_at": "video_published_at",
                                              "title": "video_title"})
    df = raw.merge(vmeta, on="video_id", how="inner")
    df["channel_hash"] = df["channel_id"].map(anon)   # keep channel grouping, drop raw id later
    steps = [("collected", len(df))]

    df = extract_features(df)
    df = df[~df["is_spam"]];                                  steps.append(("spam removed", len(df)))
    df = df[df["arabic_ratio"] >= min_arabic];                steps.append((f"arabic_ratio >= {min_arabic}", len(df)))
    df = df[df["n_words"] >= min_words];                      steps.append((f">= {min_words} words", len(df)))
    df = df[df["n_words"] <= 300];                            steps.append(("<= 300 words", len(df)))
    df = df.drop_duplicates(["video_id", "text_clean"]);      steps.append(("exact duplicates (per video)", len(df)))
    df = df[~near_duplicate_mask(df["text_clean"], df["video_id"])]
    steps.append(("near duplicates (cos >= .85)", len(df)))

    report = pd.DataFrame(steps, columns=["step", "remaining"])
    report["removed"] = (-report["remaining"].diff()).fillna(0).astype(int)
    # Privacy: drop raw channel id of the video owner too (keep title/hash for grouping)
    df = df.drop(columns=["channel_id"]).reset_index(drop=True)
    return df, report

if __name__ == "__main__" and not os.environ.get("EDUARABIA_TEST"):
    videos = pd.read_csv(VIDEOS_CSV)
    clean, filter_report = build_dataset(videos)
    print(filter_report.to_string(index=False))
    stamp = datetime.now().strftime("%Y%m%d")
    clean.to_csv(OUT_DIR / f"eduarabia_v2_clean_{stamp}.csv", index=False, encoding="utf-8-sig")
    filter_report.to_csv(OUT_DIR / "filtering_report.csv", index=False)

# %%
# ============================================================
# 9) SUMMARY TABLES + ANNOTATION SAMPLE — الملخص وعينة التوسيم اليدوي
# ============================================================
def corpus_summary(df):
    """Table for the paper: one row per subject."""
    g = df.groupby("subject")
    t = pd.DataFrame({
        "videos":          g["video_id"].nunique(),
        "channels":        g["channel_hash"].nunique(),
        "comments":        g.size(),
        "replies_%":       (g["is_reply"].mean() * 100).round(1),
        "avg_words":       g["n_words"].mean().round(1),
        "questions_%":     (g["has_question"].mean() * 100).round(1),
        "code_switch_%":   (g["code_switching"].mean() * 100).round(1),
        "dialect_marked_%":((g["dialect_marker"].apply(lambda s: (s != "MSA_or_Unmarked").mean())) * 100).round(1),
        "unique_authors":  g["author_hash"].nunique(),
    })
    total = pd.DataFrame({
        "videos": [df["video_id"].nunique()], "channels": [df["channel_hash"].nunique()],
        "comments": [len(df)], "replies_%": [round(df["is_reply"].mean() * 100, 1)],
        "avg_words": [round(df["n_words"].mean(), 1)],
        "questions_%": [round(df["has_question"].mean() * 100, 1)],
        "code_switch_%": [round(df["code_switching"].mean() * 100, 1)],
        "dialect_marked_%": [round((df["dialect_marker"] != "MSA_or_Unmarked").mean() * 100, 1)],
        "unique_authors": [df["author_hash"].nunique()]}, index=["TOTAL"])
    return pd.concat([t, total])

def annotation_sample(df, n_total=3000, per_subject_min=200, seed=RANDOM_SEED):
    """
    Stratified sample for HUMAN annotation (3 annotators).
    - equal-ish share per subject (min per_subject_min)
    - oversamples likely-negative comments (lexicon cue) so the rare class has enough examples
    - shuffled, with an ID so the three annotators' files can be merged later.
    """
    neg_cue = re.compile(r"ما فهمت|مش فاهم|مو فاهم|مافهمت|صعب|معقد|ممل|سيء|غلط|خطا|مشكله|ما وضح|"
                         r"مش واضح|سريع جدا|الصوت|ضعيف|سيئ|زعلان|للاسف|لا افهم")
    parts = []
    subjects = df["subject"].unique()
    per_subj = max(per_subject_min, n_total // len(subjects))
    for s in subjects:
        sub = df[df["subject"] == s]
        neg = sub[sub["text_clean"].str.contains(neg_cue)]
        k_neg = min(len(neg), per_subj // 4)                   # up to 25% "likely negative"
        rest = sub.drop(neg.index)
        k_rest = min(len(rest), per_subj - k_neg)
        parts += [neg.sample(k_neg, random_state=seed), rest.sample(k_rest, random_state=seed)]
    samp = pd.concat(parts).sample(frac=1, random_state=seed)
    cols = ["comment_id", "subject", "video_title", "text_original"]
    out = samp[cols].copy()
    for a in ("A1", "A2", "A3"):
        out[f"sentiment_{a}"] = ""     # positive / neutral / negative
        out[f"category_{a}"]  = ""     # see guideline sheet
    return out.reset_index(drop=True)

GUIDELINES = pd.DataFrame([
    ("sentiment", "positive", "Praise, thanks, enthusiasm, satisfaction with the lesson/teacher.", "جزاك الله خير شرح رائع"),
    ("sentiment", "neutral",  "Questions, information, requests, timestamps, neutral statements.", "هل يوجد جزء ثاني للدرس؟"),
    ("sentiment", "negative", "Difficulty, confusion, complaint, criticism (even if polite).", "ما فهمت النقطه الاخيره الشرح سريع"),
    ("category", "Gratitude_Praise", "Thanks, blessing or praise.", "بارك الله فيك يا استاذ"),
    ("category", "Question_Content", "Question about the subject matter.", "ليه بنقلب الاشاره هنا؟"),
    ("category", "Request_Resource", "Asks for a new video, file, playlist, exercise.", "ممكن فيديو عن الاعداد المركبه"),
    ("category", "Confusion_Difficulty", "States not understanding / finding it hard.", "مش فاهم خالص الجزء ده"),
    ("category", "Criticism_Suggestion", "Criticises or suggests improvement (audio, pace...).", "الصوت واطي ياريت تعلي المايك"),
    ("category", "Answer_Help_Peer", "Answers or explains something to another viewer.", "الحل انك تضرب الطرفين في 2"),
    ("category", "Personal_Experience", "Shares own story, exam result, study plan.", "جبت الدرجه النهائيه بسببك"),
    ("category", "Religious_Social", "Prayer, greeting, social chat without content.", "اللهم وفقنا جميعا"),
    ("category", "Off_Topic_Other", "Unrelated to the lesson.", "مين بيتفرج 2026"),
], columns=["layer", "label", "definition", "example"])

if __name__ == "__main__" and not os.environ.get("EDUARABIA_TEST"):
    summary = corpus_summary(clean)
    print(summary.to_string())
    summary.to_csv(OUT_DIR / "table_corpus_by_subject.csv", encoding="utf-8-sig")
    ann = annotation_sample(clean)
    with pd.ExcelWriter(OUT_DIR / "annotation_sample.xlsx") as xw:
        ann.to_excel(xw, sheet_name="to_annotate", index=False)
        GUIDELINES.to_excel(xw, sheet_name="guidelines", index=False)
    json.dump({"created": datetime.now().isoformat(), "videos": int(clean["video_id"].nunique()),
               "comments": int(len(clean)), "subjects": clean["subject"].value_counts().to_dict(),
               "filtering": filter_report.to_dict("records")},
              open(OUT_DIR / "collection_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nAnnotation sample: {len(ann)} rows -> {OUT_DIR/'annotation_sample.xlsx'}")
    print("Give one copy to each of 3 annotators; each fills only his/her own columns.")
