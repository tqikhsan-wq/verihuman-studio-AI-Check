"""
Train the multi-signal AI vs Human text detection ensemble from the 7 Parquet shards
(1.39M rows) in d:\\document_cek_ai, scrubbing dataset-specific formatting artifacts
so the models generalize cleanly to real-world English & Bahasa Indonesia texts.
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple

import joblib
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from scipy.special import logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.text_utils import (
    ALL_FEATURE_NAMES,
    UNIVERSAL_FEATURE_NAMES,
    extract_stylometric_features,
    normalize_text,
    split_sentences,
)


def _clean_and_extract_chunk(records: List[Tuple[str, int]]) -> List[Tuple[str, int, np.ndarray]]:
    """Worker function: clean raw text, discard short fragments, extract 32 stylometric features."""
    out = []
    for raw_text, label in records:
        cleaned = normalize_text(raw_text, strip_training_artifacts=True)
        if len(cleaned) < 90:
            continue
        feats = extract_stylometric_features(cleaned, lang="en")
        out.append((cleaned, label, feats))
    return out


def _extract_feats_only(texts: List[str]) -> np.ndarray:
    return np.vstack([extract_stylometric_features(t, lang="en") for t in texts])


def load_stratified_corpus(
    per_class_target: int = 90_000,
    seed: int = 42,
) -> Tuple[List[str], List[int]]:
    """Sample balanced Human and AI texts proportionally across all 7 Parquet shards."""
    files = sorted(glob.glob(os.path.join(ROOT_DIR, "train-*.parquet")))
    if not files:
        raise FileNotFoundError("No train-*.parquet files found in workspace!")

    print(f"Found {len(files)} parquet shards. Scanning class counts per shard...")
    shard_counts = []
    total_h, total_a = 0, 0
    for f in files:
        df_c = pl.scan_parquet(f).group_by("source").len().collect()
        cmap = dict(zip(df_c["source"].to_list(), df_c["len"].to_list()))
        nh = cmap.get("human", 0)
        na = cmap.get("ai", 0)
        shard_counts.append((f, nh, na))
        total_h += nh
        total_a += na

    print(f"Total dataset rows: human={total_h:,}, ai={total_a:,} (total={total_h+total_a:,})")

    # Oversample slightly by 8% before cleaning to absorb <90-char filter drops
    oversample = 1.08
    raw_records: List[Tuple[str, int]] = []

    for f, nh, na in shard_counts:
        df = pl.read_parquet(f, columns=["source", "text"])
        if nh > 0:
            take_h = min(nh, int(math.ceil(per_class_target * oversample * (nh / total_h))))
            sub_h = df.filter(pl.col("source") == "human").sample(n=take_h, seed=seed)
            raw_records.extend((t, 0) for t in sub_h["text"].to_list() if t)
        if na > 0:
            take_a = min(na, int(math.ceil(per_class_target * oversample * (na / total_a))))
            sub_a = df.filter(pl.col("source") == "ai").sample(n=take_a, seed=seed)
            raw_records.extend((t, 1) for t in sub_a["text"].to_list() if t)
        print(f"  Sampled from {os.path.basename(f)} -> cumulative raw records: {len(raw_records):,}")
        del df

    rng = random.Random(seed)
    rng.shuffle(raw_records)
    return [r[0] for r in raw_records], [r[1] for r in raw_records]


def make_short_excerpts(
    texts: List[str],
    labels: List[int],
    n_excerpts: int = 24_000,
    seed: int = 42,
) -> Tuple[List[str], List[int]]:
    """Create 1-to-3 sentence short excerpts so the detector excels on short passages & sentence windows."""
    rng = random.Random(seed)
    idxs = list(range(len(texts)))
    rng.shuffle(idxs)
    short_texts: List[str] = []
    short_labels: List[int] = []

    for idx in idxs:
        if len(short_texts) >= n_excerpts:
            break
        sents = split_sentences(texts[idx])
        if len(sents) < 3:
            continue
        k = rng.choice([1, 2, 2, 3])
        start = rng.randint(0, len(sents) - k)
        snippet = " ".join(sents[start : start + k]).strip()
        if 75 <= len(snippet) <= 550:
            short_texts.append(snippet)
            short_labels.append(labels[idx])

    return short_texts, short_labels


def _clip_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-4, 1.0 - 1e-4))


def main():
    t_start = time.time()
    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Sample 180k raw rows across all 7 shards
    raw_texts, raw_labels = load_stratified_corpus(per_class_target=90_000, seed=42)

    # 2. Parallel artifact scrubbing + 32-feature stylometric extraction
    print(f"Cleaning {len(raw_texts):,} texts & extracting 32 stylometric/burstiness features in parallel...")
    t0 = time.time()
    pairs = list(zip(raw_texts, raw_labels))
    del raw_texts, raw_labels

    n_workers = min(8, os.cpu_count() or 4)
    chunk_size = math.ceil(len(pairs) / (n_workers * 4))
    chunks = [pairs[i : i + chunk_size] for i in range(0, len(pairs), chunk_size)]
    del pairs

    cleaned_texts: List[str] = []
    cleaned_labels: List[int] = []
    feat_list: List[np.ndarray] = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_clean_and_extract_chunk, chunks):
            for txt, lbl, ft in res:
                cleaned_texts.append(txt)
                cleaned_labels.append(lbl)
                feat_list.append(ft)
    del chunks

    X_stylo_all = np.vstack(feat_list)
    y_all = np.array(cleaned_labels, dtype=np.int32)
    del feat_list, cleaned_labels
    print(
        f"Cleaned corpus: {len(cleaned_texts):,} docs "
        f"(Human={(y_all==0).sum():,}, AI={(y_all==1).sum():,}) in {time.time()-t0:.1f}s"
    )

    # 3. Strict Train / Calibration / Held-out Test Split (zero leakage!)
    idx_all = np.arange(len(cleaned_texts))
    idx_train_full, idx_test = train_test_split(
        idx_all, test_size=24_000, stratify=y_all, random_state=42
    )
    idx_train, idx_cal = train_test_split(
        idx_train_full, test_size=16_000, stratify=y_all[idx_train_full], random_state=42
    )

    train_texts = [cleaned_texts[i] for i in idx_train]
    y_train = y_all[idx_train]
    X_stylo_train = X_stylo_all[idx_train]

    cal_texts = [cleaned_texts[i] for i in idx_cal]
    y_cal = y_all[idx_cal]
    X_stylo_cal = X_stylo_all[idx_cal]

    test_texts = [cleaned_texts[i] for i in idx_test]
    y_test = y_all[idx_test]
    X_stylo_test = X_stylo_all[idx_test]

    del cleaned_texts

    # 4. Augment training & calibration sets with short 1-3 sentence excerpts (from their own splits only!)
    print("Generating short 1-3 sentence excerpts for short-text & sentence-level robustness...")
    short_tr_texts, short_tr_y = make_short_excerpts(train_texts, y_train.tolist(), n_excerpts=24_000, seed=42)
    short_cal_texts, short_cal_y = make_short_excerpts(cal_texts, y_cal.tolist(), n_excerpts=4_000, seed=43)
    short_te_texts, short_te_y = make_short_excerpts(test_texts, y_test.tolist(), n_excerpts=4_000, seed=44)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        sh_tr_chunks = [short_tr_texts[i : i + 2000] for i in range(0, len(short_tr_texts), 2000)]
        X_stylo_short_tr = np.vstack(list(pool.map(_extract_feats_only, sh_tr_chunks)))
    X_stylo_short_cal = _extract_feats_only(short_cal_texts)
    X_stylo_short_te = _extract_feats_only(short_te_texts)

    train_texts_aug = train_texts + short_tr_texts
    y_train_aug = np.concatenate([y_train, np.array(short_tr_y, dtype=np.int32)])
    X_stylo_train_aug = np.vstack([X_stylo_train, X_stylo_short_tr])

    cal_texts_aug = cal_texts + short_cal_texts
    y_cal_aug = np.concatenate([y_cal, np.array(short_cal_y, dtype=np.int32)])
    X_stylo_cal_aug = np.vstack([X_stylo_cal, X_stylo_short_cal])

    print(f"Augmented train size: {len(train_texts_aug):,}, cal size: {len(cal_texts_aug):,}, test size: {len(test_texts):,}")

    # 5. Model A: Word + Phrase TF-IDF (1-3 ngrams) + Calibrated Logistic Regression
    print("Training Model A: Word/Phrase TF-IDF (1-3 n-grams, 120k features) + LogisticRegression...")
    t0 = time.time()
    tfidf_word = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=120_000,
        min_df=4,
        max_df=0.97,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )
    Xw_tr = tfidf_word.fit_transform(train_texts_aug)
    clf_word = LogisticRegression(C=2.0, max_iter=300, solver="lbfgs")
    clf_word.fit(Xw_tr, y_train_aug)
    del Xw_tr
    print(f"  Model A trained in {time.time()-t0:.1f}s")

    # 6. Model B: Character Word-Boundary TF-IDF (3-5 char_wb) + Calibrated LinearSVC
    print("Training Model B: Char-WB TF-IDF (3-5 chars, 75k features) + Calibrated LinearSVC...")
    t0 = time.time()
    # Subsample 110k from train_texts_aug for char_wb speed & memory efficiency
    rng_np = np.random.RandomState(42)
    char_sub_idx = rng_np.choice(len(train_texts_aug), size=min(110_000, len(train_texts_aug)), replace=False)
    char_tr_texts = [train_texts_aug[i] for i in char_sub_idx]
    char_tr_y = y_train_aug[char_sub_idx]

    tfidf_char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=75_000,
        min_df=5,
        max_df=0.98,
        sublinear_tf=True,
        dtype=np.float32,
    )
    Xc_tr = tfidf_char.fit_transform(char_tr_texts)
    clf_char = CalibratedClassifierCV(LinearSVC(C=0.75, max_iter=1500, random_state=42), cv=3, method="sigmoid")
    clf_char.fit(Xc_tr, char_tr_y)
    del Xc_tr, char_tr_texts
    print(f"  Model B trained in {time.time()-t0:.1f}s")

    # 7. Model C: Full 32-feature Stylometric & Burstiness LightGBM
    print("Training Model C: Full 32-feature Stylometric & Burstiness LightGBM...")
    t0 = time.time()
    lgbm_stylo_full = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=40,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_stylo_full.fit(X_stylo_train_aug, y_train_aug)

    # 8. Model D: Language-Agnostic 28-feature Universal Burstiness LightGBM (transfers to Bahasa Indonesia!)
    print("Training Model D: Universal 28-feature Language-Agnostic Burstiness LightGBM...")
    n_univ = len(UNIVERSAL_FEATURE_NAMES)
    lgbm_stylo_univ = LGBMClassifier(
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=50,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_stylo_univ.fit(X_stylo_train_aug[:, :n_univ], y_train_aug)
    print(f"  Models C & D trained in {time.time()-t0:.1f}s")

    # 9. Model E: Stacked Meta-Calibrator on held-out Calibration Set (16k full + 4k short)
    print("Fitting Stacked Meta-Calibrator on calibration split...")
    pw_cal = clf_word.predict_proba(tfidf_word.transform(cal_texts_aug))[:, 1]
    pc_cal = clf_char.predict_proba(tfidf_char.transform(cal_texts_aug))[:, 1]
    ps_cal = lgbm_stylo_full.predict_proba(X_stylo_cal_aug)[:, 1]

    X_meta_cal = np.column_stack([
        _clip_logit(pw_cal),
        _clip_logit(pc_cal),
        _clip_logit(ps_cal),
        X_stylo_cal_aug[:, 0],  # log_word_count interaction awareness
    ])
    meta_en = LogisticRegression(C=1.0, max_iter=300)
    meta_en.fit(X_meta_cal, y_cal_aug)

    # 10. Evaluate on strictly held-out 24,000 full documents + 4,000 short passages!
    print("Evaluating on strictly held-out 24,000 full documents + 4,000 short excerpts...")
    pw_te = clf_word.predict_proba(tfidf_word.transform(test_texts))[:, 1]
    pc_te = clf_char.predict_proba(tfidf_char.transform(test_texts))[:, 1]
    ps_te = lgbm_stylo_full.predict_proba(X_stylo_test)[:, 1]
    pu_te = lgbm_stylo_univ.predict_proba(X_stylo_test[:, :n_univ])[:, 1]

    X_meta_te = np.column_stack([
        _clip_logit(pw_te),
        _clip_logit(pc_te),
        _clip_logit(ps_te),
        X_stylo_test[:, 0],
    ])
    p_ens_te = meta_en.predict_proba(X_meta_te)[:, 1]
    pred_te = (p_ens_te >= 0.5).astype(int)

    # Short excerpt test evaluation
    pw_ste = clf_word.predict_proba(tfidf_word.transform(short_te_texts))[:, 1]
    pc_ste = clf_char.predict_proba(tfidf_char.transform(short_te_texts))[:, 1]
    ps_ste = lgbm_stylo_full.predict_proba(X_stylo_short_te)[:, 1]
    X_meta_ste = np.column_stack([
        _clip_logit(pw_ste),
        _clip_logit(pc_ste),
        _clip_logit(ps_ste),
        X_stylo_short_te[:, 0],
    ])
    p_ens_ste = meta_en.predict_proba(X_meta_ste)[:, 1]
    y_short_te_arr = np.array(short_te_y, dtype=np.int32)
    pred_ste = (p_ens_ste >= 0.5).astype(int)

    # Top feature importances for transparency in UI
    importances = dict(
        sorted(
            zip(ALL_FEATURE_NAMES, [int(x) for x in lgbm_stylo_full.feature_importances_]),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    metrics = {
        "dataset_total_rows": 1_392_522,
        "train_augmented_rows": int(len(train_texts_aug)),
        "calibration_rows": int(len(cal_texts_aug)),
        "heldout_test_docs": int(len(test_texts)),
        "heldout_short_excerpts": int(len(short_te_texts)),
        "full_doc_metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, p_ens_te)), 5),
            "accuracy": round(float(accuracy_score(y_test, pred_te)), 5),
            "precision": round(float(precision_score(y_test, pred_te)), 5),
            "recall": round(float(recall_score(y_test, pred_te)), 5),
            "f1": round(float(f1_score(y_test, pred_te)), 5),
            "brier_score": round(float(brier_score_loss(y_test, p_ens_te)), 5),
            "word_model_auc": round(float(roc_auc_score(y_test, pw_te)), 5),
            "char_model_auc": round(float(roc_auc_score(y_test, pc_te)), 5),
            "stylo_full_auc": round(float(roc_auc_score(y_test, ps_te)), 5),
            "stylo_universal_auc": round(float(roc_auc_score(y_test, pu_te)), 5),
        },
        "short_excerpt_metrics": {
            "roc_auc": round(float(roc_auc_score(y_short_te_arr, p_ens_ste)), 5),
            "accuracy": round(float(accuracy_score(y_short_te_arr, pred_ste)), 5),
            "f1": round(float(f1_score(y_short_te_arr, pred_ste)), 5),
        },
        "meta_weights": [round(float(w), 4) for w in meta_en.coef_[0]],
        "top_stylometric_features": dict(list(importances.items())[:12]),
        "training_seconds": round(time.time() - t_start, 1),
    }

    print("\n=== TRAINING COMPLETE ===")
    print(json.dumps(metrics, indent=2))

    bundle = {
        "version": "1.0.0",
        "tfidf_word": tfidf_word,
        "clf_word": clf_word,
        "tfidf_char": tfidf_char,
        "clf_char": clf_char,
        "lgbm_stylo_full": lgbm_stylo_full,
        "lgbm_stylo_univ": lgbm_stylo_univ,
        "meta_en": meta_en,
        "feature_names": ALL_FEATURE_NAMES,
        "universal_feature_names": UNIVERSAL_FEATURE_NAMES,
        "metrics": metrics,
    }
    bundle_path = os.path.join(models_dir, "detector_bundle.joblib")
    joblib.dump(bundle, bundle_path, compress=3)
    metrics_path = os.path.join(models_dir, "training_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model bundle to {bundle_path} ({os.path.getsize(bundle_path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
