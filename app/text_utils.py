"""
Text cleaning, language detection (Indonesian & English), sentence segmentation,
document structure separation (headings, bullet lists, bibliography vs body prose),
and stylometric/burstiness feature extraction.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

# Precompiled regexes
RE_SMART_DOUBLE = re.compile(r"[“”«»]")
RE_SMART_SINGLE = re.compile(r"[‘’`´]")
RE_PTB_OPEN = re.compile(r"``\s*")
RE_PTB_CLOSE = re.compile(r"\s*''")
RE_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?;:%)\]])")
RE_SPACE_AFTER_OPEN = re.compile(r"([(\[])\s+")
RE_CONTRACTIONS_SPACE = re.compile(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", re.IGNORECASE)
RE_MULTI_SPACE = re.compile(r"[ \t]{2,}")
RE_NEWLINE_SPACES = re.compile(r"[ \t]*\n[ \t]*")
RE_MULTI_NEWLINE = re.compile(r"\n{3,}")

RE_ESSAY_HEADER = re.compile(
    r"^[^\n]{3,140}?\b(?:Essay|Report|Term Paper|Research Paper|Case Study|Critical Writing|Book Review)\s*(?:\([^)\n]{1,50}\))?\s*\n+",
    re.IGNORECASE,
)
RE_BYLINE_HEADER = re.compile(r"^(?:by|By|BY)\s*\n+")
RE_QA_PREFIX = re.compile(
    r"^\s*(?:Answer\s*:|Response\s*:|Output\s*:)\s*",
    re.IGNORECASE,
)
RE_TOC_BLOCK = re.compile(
    r"Table of Contents\s*(?:\n\s*\d+\.\s*[^\n]+)+",
    re.IGNORECASE,
)

# Sentence splitting preserving abbreviations (Indonesian + English)
RE_ABBREV = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Fig|No|Vol|hlm|dsb|dll|dkk|Sdr|Bpk|Ny|Ir|H|Hj|PT|CV|TbK|M\.Pd|S\.Kom|M\.Kom|Ph\.D|et al)\.",
    re.IGNORECASE,
)
RE_ACRONYM = re.compile(r"\b([A-Z])\.([A-Z])\.")
RE_DECIMAL_NUM = re.compile(r"(\d)\.(\d)")
RE_LIST_NUM = re.compile(r"(?m)^(\s*\d+)\.(\s+)")
RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9À-ÖØ-Þ])|\n+")
RE_WORDS = re.compile(r"\b[\w'-]+\b", re.UNICODE)

# Document structure patterns (for .DOCX / .PDF academic, corporate, and ChatGPT formatted docs)
RE_HEADING_PREFIX = re.compile(
    r"^(?:BAB\s+[IVXLCDM0-9]+|CHAPTER\s+\d+|BAGIAN\s+[A-Z0-9]+|"
    r"(?:[A-Z]|\d+(?:\.\d+){0,3})[.)]\s+[A-ZÀ-ÖØ-Þ][^\n.!?]{1,75}|"
    r"#{1,6}\s+.+|"
    r"(?:ABSTRAK|ABSTRACT|PENDAHULUAN|LATAR BELAKANG|RUMUSAN MASALAH|TUJUAN PENELITIAN|"
    r"TINJAUAN PUSTAKA|METODOLOGI|METODE PENELITIAN|HASIL DAN PEMBAHASAN|PEMBAHASAN|"
    r"KESIMPULAN|SIMPULAN|SARAN|PENUTUP|DAFTAR PUSTAKA|REFERENSI|REFERENCES|BIBLIOGRAPHY|"
    r"INTRODUCTION|METHODOLOGY|RESULTS|DISCUSSION|CONCLUSION|EXECUTIVE SUMMARY))$",
    re.IGNORECASE,
)
# Classic LLM list item: "- **Judul Poin**: Penjelasan..." or "1. Efisiensi Waktu: Penggunaan..."
RE_COLON_LIST_ITEM = re.compile(
    r"^(?:[-•*▪◦]|\d+[.)]|[a-zA-Z][.)])\s*\*{0,2}[A-ZÀ-ÖØ-Þ][^*:\n]{2,55}\*{0,2}\s*:\s+.{15,}$"
)
RE_ANY_BULLET_LINE = re.compile(r"^(?:[-•*▪◦]|\d+[.)])\s+.+")
RE_REFERENCE_ENTRY = re.compile(
    r"^(?:\[\d+\]\s+.+|[A-Z][a-zA-Z'-]+,\s*(?:[A-Z]\.\s*)+.*\(\d{4}[a-z]?\)\..*|.*(?:https?://|doi\.org/|DOI:\s*10\.).*)$"
)
RE_METADATA_LINE = re.compile(
    r"^(?:Oleh|Penulis|Nama|NIM|NPM|Kelas|Dosen|Program Studi|Fakultas|Universitas|Tanggal|Author|Date)\s*[:].*$",
    re.IGNORECASE,
)

# Stopwords for deterministic bilingual detection
ID_STOPWORDS = frozenset({
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "adalah",
    "ini", "itu", "dalam", "tidak", "akan", "juga", "atau", "dapat", "bisa",
    "oleh", "sebagai", "karena", "bahwa", "secara", "lebih", "telah", "sudah",
    "mereka", "kita", "kami", "saya", "anda", "hal", "tersebut", "namun",
    "tetapi", "sehingga", "serta", "antara", "seperti", "merupakan", "menjadi",
    "memiliki", "melalui", "terhadap", "berbagai", "sangat", "banyak", "saat",
    "ketika", "jika", "apabila", "agar", "supaya", "masih", "hanya", "bukan",
    "ada", "para", "setiap", "suatu", "lain", "nya", "pun", "enggak", "nggak",
    "banget", "gimana", "kalau", "kalo", "aja", "saja", "udah", "belum",
})

EN_STOPWORDS = frozenset({
    "the", "and", "to", "of", "in", "that", "is", "for", "it", "with", "as",
    "was", "on", "are", "be", "by", "this", "have", "from", "or", "at", "but",
    "not", "an", "they", "which", "you", "one", "all", "their", "there", "can",
    "has", "more", "we", "will", "would", "about", "who", "so", "up", "out",
    "if", "into", "than", "them", "some", "could", "other", "these", "its",
})

# High-precision English AI discourse / template markers
EN_AI_PHRASES = [
    "in conclusion", "to summarize", "in summary", "furthermore", "moreover",
    "additionally", "consequently", "nevertheless", "nonetheless", "it is important to note",
    "it is worth noting", "it is crucial to", "plays a crucial role", "plays a vital role",
    "plays a pivotal role", "significant impact", "delve into", "rich tapestry",
    "testament to", "multifaceted", "in today's fast-paced", "in today's digital",
    "comprehensive overview", "on the other hand", "first and foremost",
    "not only", "but also", "ultimately", "in essence", "by doing so",
    "fostering a", "leveraging", "underscores the", "paramount", "navigating the",
    "landscape of", "realm of", "beacon of", "shed light on", "a wide range of",
    "seamlessly", "game-changer", "revolutionizing", "holistic approach",
]

# High-precision Indonesian AI discourse / template markers (expanded for ChatGPT/Gemini/Claude ID)
ID_AI_PHRASES = [
    "di era digital", "di tengah perkembangan", "dalam konteks ini", "penting untuk dicatat",
    "penting untuk diingat", "penting untuk dipahami", "perlu dicatat bahwa", "perlu diingat bahwa",
    "secara keseluruhan", "dapat disimpulkan bahwa", "kesimpulannya,", "dengan demikian,",
    "lebih lanjut,", "selain itu,", "oleh karena itu,", "tidak hanya", "tetapi juga",
    "namun demikian,", "di sisi lain,", "pada akhirnya,", "hal ini menunjukkan bahwa",
    "memainkan peran penting", "memegang peranan penting", "memiliki peran krusial",
    "memberikan dampak signifikan", "secara signifikan", "secara efektif dan efisien",
    "berbagai macam", "seiring dengan perkembangan", "tidak dapat dipungkiri",
    "tak dapat dipungkiri", "merupakan langkah penting", "secara komprehensif",
    "pendekatan holistik", "mengoptimalkan", "memfasilitasi", "mengintegrasikan",
    "masa depan yang berkelanjutan", "menghadirkan tantangan", "menawarkan berbagai",
    "menjadi kunci utama", "dalam dunia yang terus berubah", "bukan sekadar",
    "melainkan juga", "sangatlah penting", "patut diperhatikan",
]

ID_HUMAN_MARKERS = [
    "sih", "kok", "dong", "deh", "nih", "kan", "banget", "nggak", "enggak",
    "gimana", "kayak", "kayaknya", "gitu", "soalnya", "lagian",
    "padahal", "malah", "justru", "entah", "barangkali", "jangan-jangan", "yah",
    "wah", "nah", "eh", "lho", "loh", "tahu-tahu", "gara-gara", "bikin",
    "bakal", "udah", "aja", "kalo", "gue", "aku", "usut punya usut", "walhasil",
]

EN_HUMAN_MARKERS = [
    "honestly", "frankly", "anyway", "actually", "pretty much", "kind of", "sort of",
    "gonna", "wanna", "gotta", "yeah", "nope", "stuff", "crazy", "weird",
    "i guess", "i suppose", "hell", "damn", "ugh", "wow", "haha",
]


def normalize_text(text: str, strip_training_artifacts: bool = False) -> str:
    """Normalize punctuation/quotes and optionally scrub dataset-specific artifacts."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = RE_SMART_DOUBLE.sub('"', s)
    s = RE_SMART_SINGLE.sub("'", s)
    s = RE_PTB_OPEN.sub('"', s)
    s = RE_PTB_CLOSE.sub('"', s)
    s = RE_CONTRACTIONS_SPACE.sub(r"\1", s)
    s = RE_SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = RE_SPACE_AFTER_OPEN.sub(r"\1", s)
    s = RE_NEWLINE_SPACES.sub("\n", s)

    if strip_training_artifacts:
        s = s.strip()
        s = RE_BYLINE_HEADER.sub("", s)
        s = RE_ESSAY_HEADER.sub("", s)
        s = RE_TOC_BLOCK.sub("", s)
        s = RE_QA_PREFIX.sub("", s)
        s = s.strip()
        if s and s[0].islower():
            m = re.search(r"[.!?]\s+([A-Z\"])", s[:240])
            if m:
                s = s[m.start(1):]

    s = RE_MULTI_SPACE.sub(" ", s)
    s = RE_MULTI_NEWLINE.sub("\n\n", s)
    return s.strip()


def detect_language(text: str) -> str:
    """Fast deterministic detection between Bahasa Indonesia ('id') and English ('en')."""
    words = [w.lower() for w in RE_WORDS.findall(text[:5000])]
    if not words:
        return "en"
    id_hits = sum(1 for w in words if w in ID_STOPWORDS)
    en_hits = sum(1 for w in words if w in EN_STOPWORDS)
    id_affix = sum(
        1 for w in words
        if len(w) > 6 and (w.endswith("nya") or w.endswith("kan") or (w.startswith("me") and w.endswith("an")))
    )
    if (id_hits + 0.5 * id_affix) > max(2, en_hits * 0.85):
        return "id"
    return "en"


def split_sentences(text: str) -> List[str]:
    """Split text into clean sentences/lines while preserving abbreviations and section numbering."""
    if not text or not text.strip():
        return []
    cleaned = text.replace("\r\n", "\n").strip()
    masked = RE_ABBREV.sub(lambda m: m.group(0)[:-1] + "<DOT>", cleaned)
    masked = RE_ACRONYM.sub(r"\1<DOT>\2<DOT>", masked)
    masked = RE_DECIMAL_NUM.sub(r"\1<DOT>\2", masked)
    masked = RE_LIST_NUM.sub(r"\1<DOT>\2", masked)
    raw_parts = RE_SENT_SPLIT.split(masked)
    sentences = []
    for part in raw_parts:
        sent = part.replace("<DOT>", ".").strip()
        if sent:
            sentences.append(sent)
    return sentences


def classify_sentence_kind(sent: str, in_references_section: bool = False) -> str:
    """
    Classify a segmented line/sentence into:
    - 'heading': Chapter/section title, metadata line, short unpunctuated header
    - 'reference': Bibliography/citation entry
    - 'colon_list': LLM-characteristic bullet/numbered item with bold/titled colon prefix
    - 'prose': Normal body sentence
    """
    s = sent.strip()
    if not s:
        return "heading"

    if in_references_section:
        return "reference"

    if RE_METADATA_LINE.match(s) or RE_HEADING_PREFIX.match(s):
        return "heading"

    if RE_REFERENCE_ENTRY.match(s):
        return "reference"

    if RE_COLON_LIST_ITEM.match(s):
        return "colon_list"

    words = RE_WORDS.findall(s)
    nw = len(words)

    # All-uppercase short/medium line = heading
    alpha_chars = [c for c in s if c.isalpha()]
    if alpha_chars and (sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) > 0.82) and nw <= 18:
        return "heading"

    # Unpunctuated short line (e.g. Title or Subheading in DOCX/PDF)
    if nw <= 12 and not s.endswith((".", "!", "?", '"', "'", ")")):
        return "heading"

    # Very short fragment (< 4 words) like page number or table label
    if nw < 4 and not s.endswith(("!", "?")):
        return "heading"

    return "prose"


def analyze_document_structure(text: str, sentences: List[str]) -> Dict[str, object]:
    """
    Separate true prose sentences from headings/references/lists so DOCX/PDF structure
    never corrupts Burstiness, while explicitly quantifying LLM formatting habits.
    """
    kinds: List[str] = []
    in_refs = False
    for s in sentences:
        s_clean = s.strip()
        if re.match(r"^(?:DAFTAR PUSTAKA|REFERENSI|REFERENCES|BIBLIOGRAPHY)\s*$", s_clean, re.IGNORECASE):
            in_refs = True
            kinds.append("heading")
            continue
        k = classify_sentence_kind(s_clean, in_references_section=in_refs)
        kinds.append(k)

    prose_sents = [s for s, k in zip(sentences, kinds) if k in ("prose", "colon_list")]
    pure_prose_sents = [s for s, k in zip(sentences, kinds) if k == "prose"]
    target_sents = pure_prose_sents if len(pure_prose_sents) >= 3 else prose_sents

    if target_sents:
        lens = np.array([max(1, len(RE_WORDS.findall(s))) for s in target_sents], dtype=np.float32)
        p_mean = float(np.mean(lens))
        p_std = float(np.std(lens)) if len(lens) > 1 else 0.0
        p_cv = p_std / (p_mean + 1e-5)
        p_jump = float(np.mean(np.abs(np.diff(lens)))) / (p_mean + 1e-5) if len(lens) > 1 else 0.0
        p_short = float(np.mean(lens <= 8))
    else:
        p_mean, p_std, p_cv, p_jump, p_short = 15.0, 0.0, 0.30, 0.25, 0.0

    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    n_lines = max(1, len(raw_lines))
    colon_list_count = sum(1 for k in kinds if k == "colon_list")
    bullet_line_count = sum(1 for ln in raw_lines if RE_ANY_BULLET_LINE.match(ln))
    markdown_bold_count = len(re.findall(r"\*\*[^*\n]{2,60}\*\*", text))

    content_count = max(1, sum(1 for k in kinds if k in ("prose", "colon_list")))
    return {
        "sentence_kinds": kinds,
        "prose_count": len(pure_prose_sents),
        "heading_count": sum(1 for k in kinds if k == "heading"),
        "reference_count": sum(1 for k in kinds if k == "reference"),
        "colon_list_count": colon_list_count,
        "colon_list_ratio": colon_list_count / content_count,
        "bullet_line_ratio": bullet_line_count / n_lines,
        "markdown_bold_count": markdown_bold_count,
        "prose_sent_mean": round(p_mean, 2),
        "prose_sent_std": round(p_std, 2),
        "prose_burstiness_cv": round(p_cv, 4),
        "prose_sent_jumpiness": round(p_jump, 4),
        "prose_short_sent_ratio": round(p_short, 4),
    }


def _mattr(words_lower: List[str], window: int = 50) -> float:
    n = len(words_lower)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(words_lower)) / n
    counts: Dict[str, int] = {}
    for w in words_lower[:window]:
        counts[w] = counts.get(w, 0) + 1
    unique_sum = len(counts)
    steps = 1
    step = 5
    for i in range(window, n, step):
        end = min(i + step, n)
        start_prev = i - window
        for j in range(start_prev, start_prev + (end - i)):
            old_w = words_lower[j]
            c = counts[old_w] - 1
            if c <= 0:
                del counts[old_w]
            else:
                counts[old_w] = c
        for j in range(i, end):
            new_w = words_lower[j]
            counts[new_w] = counts.get(new_w, 0) + 1
        unique_sum += len(counts)
        steps += 1
    return (unique_sum / steps) / window


UNIVERSAL_FEATURE_NAMES = [
    "log_word_count",
    "sent_count_norm",
    "sent_len_mean",
    "sent_len_std",
    "sent_len_cv",
    "sent_len_iqr",
    "sent_len_range_ratio",
    "short_sent_ratio",
    "long_sent_ratio",
    "sent_adj_diff_mean",
    "word_len_mean",
    "word_len_std",
    "long_word_ratio",
    "mattr_50",
    "hapax_ratio",
    "top_word_concentration",
    "sent_starter_diversity",
    "comma_per_100w",
    "period_per_100w",
    "question_per_100w",
    "exclam_per_100w",
    "semicolon_colon_per_100w",
    "dash_paren_per_100w",
    "quote_per_100w",
    "digit_per_100w",
    "contraction_per_100w",
    "para_len_cv",
    "uppercase_word_ratio",
]

DISCOURSE_FEATURE_NAMES = [
    "ai_phrase_per_100w",
    "human_marker_per_100w",
    "transition_sent_start_ratio",
    "nominalization_ratio",
]

ALL_FEATURE_NAMES = UNIVERSAL_FEATURE_NAMES + DISCOURSE_FEATURE_NAMES


def extract_stylometric_features(text: str, lang: str | None = None) -> np.ndarray:
    """
    Extract the 32 numerical stylometric & burstiness features (compatible with trained
    Parquet LightGBM models), using prose-filtered sentence lengths when headings exist!
    """
    if not text:
        return np.zeros(len(ALL_FEATURE_NAMES), dtype=np.float32)

    if lang is None:
        lang = detect_language(text)

    all_sentences = split_sentences(text)
    # Filter out headings & bibliography lines so they don't fake human sentence burstiness!
    prose_sentences = [
        s for s in all_sentences
        if classify_sentence_kind(s) in ("prose", "colon_list")
    ]
    sentences = prose_sentences if len(prose_sentences) >= 2 else all_sentences

    words = RE_WORDS.findall(text)
    n_words = len(words)
    if n_words == 0:
        return np.zeros(len(ALL_FEATURE_NAMES), dtype=np.float32)

    words_lower = [w.lower() for w in words]
    n_sents = max(1, len(sentences))

    sent_lens = np.array([max(1, len(RE_WORDS.findall(s))) for s in sentences], dtype=np.float32)
    if len(sent_lens) == 0:
        sent_lens = np.array([float(n_words)], dtype=np.float32)

    s_mean = float(np.mean(sent_lens))
    s_std = float(np.std(sent_lens)) if len(sent_lens) > 1 else 0.0
    s_cv = s_std / (s_mean + 1e-5)
    if len(sent_lens) >= 4:
        q75, q25 = np.percentile(sent_lens, [75, 25])
        s_iqr = float(q75 - q25) / (s_mean + 1e-5)
    else:
        s_iqr = s_cv
    s_range_ratio = float(np.max(sent_lens) - np.min(sent_lens)) / (s_mean + 1e-5) if len(sent_lens) > 1 else 0.0
    short_sent_ratio = float(np.mean(sent_lens <= 8))
    long_sent_ratio = float(np.mean(sent_lens >= 32))
    if len(sent_lens) > 1:
        sent_adj_diff_mean = float(np.mean(np.abs(np.diff(sent_lens)))) / (s_mean + 1e-5)
    else:
        sent_adj_diff_mean = 0.0

    w_lens = np.array([len(w) for w in words], dtype=np.float32)
    w_mean = float(np.mean(w_lens))
    w_std = float(np.std(w_lens))
    long_word_ratio = float(np.mean(w_lens >= 8))

    mattr = _mattr(words_lower, window=50)
    counts = Counter(words_lower)
    n_unique = max(1, len(counts))
    hapax_ratio = sum(1 for c in counts.values() if c == 1) / n_unique
    top5_share = sum(c for _, c in counts.most_common(5)) / n_words

    starters = []
    for s in sentences:
        m = RE_WORDS.search(s)
        if m:
            starters.append(m.group(0).lower())
    sent_starter_div = len(set(starters)) / max(1, len(starters))

    scale = 100.0 / n_words
    comma_rate = text.count(",") * scale
    period_rate = text.count(".") * scale
    question_rate = text.count("?") * scale
    exclam_rate = text.count("!") * scale
    semi_colon_rate = (text.count(";") + text.count(":")) * scale
    dash_paren_rate = (text.count("—") + text.count("–") + text.count(" - ") + text.count("(")) * scale
    quote_rate = (text.count('"') / 2.0) * scale
    digit_rate = sum(1 for ch in text if ch.isdigit()) * scale
    contraction_rate = sum(1 for w in words_lower if "'" in w and not w.startswith("'")) * scale

    paras = [p.strip() for p in text.split("\n\n") if p.strip() and len(p.split()) >= 12]
    if len(paras) > 1:
        p_lens = np.array([len(RE_WORDS.findall(p)) for p in paras], dtype=np.float32)
        para_cv = float(np.std(p_lens)) / (float(np.mean(p_lens)) + 1e-5)
    else:
        para_cv = 0.0

    upper_ratio = sum(1 for w in words if len(w) > 1 and w.isupper()) / n_words

    low_text = text.lower()
    if lang == "id":
        ai_hits = sum(low_text.count(p) for p in ID_AI_PHRASES)
        human_hits = sum(1 for w in words_lower if w in ID_HUMAN_MARKERS) + sum(
            low_text.count(p) for p in ("jangan-jangan", "tahu-tahu", "gara-gara", "usut punya usut")
        )
        id_trans_starts = (
            "selain itu", "lebih lanjut", "dengan demikian", "oleh karena itu",
            "namun,", "di sisi lain", "secara keseluruhan", "kesimpulannya",
            "pertama,", "kedua,", "ketiga,", "selanjutnya,", "sementara itu",
            "pada akhirnya", "dalam hal ini",
        )
        trans_sents = sum(1 for s in sentences if s.lower().lstrip().startswith(id_trans_starts))
        nom_count = sum(
            1 for w in words_lower
            if len(w) >= 8 and w.endswith("an") and (w.startswith("ke") or w.startswith("pe"))
        )
    else:
        ai_hits = sum(low_text.count(p) for p in EN_AI_PHRASES)
        human_hits = sum(low_text.count(p) for p in EN_HUMAN_MARKERS)
        en_trans_starts = (
            "furthermore", "moreover", "additionally", "consequently", "nevertheless",
            "nonetheless", "however,", "in conclusion", "to summarize", "in summary",
            "firstly", "secondly", "thirdly", "finally,", "overall,", "ultimately,",
            "on the other hand", "for instance,", "for example,", "as a result",
        )
        trans_sents = sum(1 for s in sentences if s.lower().lstrip().startswith(en_trans_starts))
        nom_count = sum(
            1 for w in words_lower
            if len(w) >= 8 and w.endswith(("tion", "tions", "ment", "ments", "ity", "ities", "ness"))
        )

    ai_phrase_rate = ai_hits * scale
    human_marker_rate = human_hits * scale
    trans_start_ratio = trans_sents / n_sents
    nom_ratio = nom_count / n_words

    return np.array([
        math.log1p(n_words),
        n_sents / (n_words / 15.0 + 1.0),
        s_mean,
        s_std,
        s_cv,
        s_iqr,
        s_range_ratio,
        short_sent_ratio,
        long_sent_ratio,
        sent_adj_diff_mean,
        w_mean,
        w_std,
        long_word_ratio,
        mattr,
        hapax_ratio,
        top5_share,
        sent_starter_div,
        comma_rate,
        period_rate,
        question_rate,
        exclam_rate,
        semi_colon_rate,
        dash_paren_rate,
        quote_rate,
        digit_rate,
        contraction_rate,
        para_cv,
        upper_ratio,
        ai_phrase_rate,
        human_marker_rate,
        trans_start_ratio,
        nom_ratio,
    ], dtype=np.float32)
