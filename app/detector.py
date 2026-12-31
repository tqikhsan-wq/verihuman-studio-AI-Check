"""
State-of-the-Art Multi-Neural GPTZero-style AI vs Human Detector (Bahasa Indonesia & English).
Combines 5 Orthogonal Pillars:
1. Multilingual Fast-DetectGPT Conditional Probability Curvature & LPR (`Qwen2.5` GGUF)
2. GLTR Token Rank Forensics (% Top-10 predictable tokens vs % >1000 human surprise tokens)
3. Fine-tuned `ModernBERT` 8k Neural Classifier (`rasbt/ai-text-detector-modernbert`) + `distilgpt2` Curvature
4. Trained 1.39M-row Parquet Ensemble (TF-IDF Word/Char + Full & Universal Stylometric LightGBM)
5. Document Structure Separation (separating headings, bullet lists, and bibliography from body prose)
"""

from __future__ import annotations

import math
import os
import threading
from typing import Dict, List, Optional

import joblib
import numpy as np
from scipy.special import expit, logit

from app.neural_scorer import modernbert_detector, shared_qwen
from app.perplexity import analyze_perplexity
from app.text_utils import (
    EN_AI_PHRASES,
    EN_HUMAN_MARKERS,
    ID_AI_PHRASES,
    ID_HUMAN_MARKERS,
    RE_WORDS,
    UNIVERSAL_FEATURE_NAMES,
    analyze_document_structure,
    detect_language,
    extract_stylometric_features,
    normalize_text,
    split_sentences,
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUNDLE_PATH = os.path.join(ROOT_DIR, "models", "detector_bundle.joblib")


def _clip_logit(p: float | np.ndarray) -> float | np.ndarray:
    return logit(np.clip(p, 1e-4, 1.0 - 1e-4))


class AIDetectorEngine:
    def __init__(self, bundle_path: str = BUNDLE_PATH):
        self.bundle_path = bundle_path
        self._bundle: Optional[dict] = None
        self._lock = threading.Lock()

    def ensure_loaded(self) -> dict:
        if self._bundle is not None:
            return self._bundle
        with self._lock:
            if self._bundle is not None:
                return self._bundle
            if not os.path.exists(self.bundle_path):
                raise FileNotFoundError(
                    f"Model deteksi belum tersedia di {self.bundle_path}. Jalankan scripts/train_detector.py terlebih dahulu."
                )
            self._bundle = joblib.load(self.bundle_path)
            return self._bundle

    def get_model_info(self) -> Dict[str, object]:
        b = self.ensure_loaded()
        return {
            "version": "2.0.0-neural-curvature",
            "metrics": b.get("metrics", {}),
            "qwen_curvature_ready": shared_qwen.is_available(),
            "modernbert_ready": modernbert_detector.is_available(),
        }

    def analyze(self, raw_text: str) -> Dict[str, object]:
        bundle = self.ensure_loaded()
        cleaned = normalize_text(raw_text, strip_training_artifacts=False)
        words = RE_WORDS.findall(cleaned)
        n_words = len(words)
        if n_words < 8:
            raise ValueError("Teks terlalu pendek untuk dianalisis. Masukkan minimal 8–15 kata.")

        lang = detect_language(cleaned)
        sentences = split_sentences(cleaned)
        if not sentences:
            sentences = [cleaned]

        # 1. Structure analysis: separate headings/references/lists from body prose
        struct = analyze_document_structure(cleaned, sentences)
        kinds: List[str] = struct["sentence_kinds"]

        # Build clean content text (excluding headings & bibliography entries) for neural scoring!
        content_indices = [i for i, k in enumerate(kinds) if k in ("prose", "colon_list")]
        if not content_indices:
            content_indices = list(range(len(sentences)))
        content_sentences = [sentences[i] for i in content_indices]
        content_text = "\n\n".join(content_sentences)

        feats = extract_stylometric_features(content_text, lang=lang)

        # 2. Neural Token Probability Curvature (Fast-DetectGPT + LPR + GLTR) on content sentences
        ppl_info = analyze_perplexity(content_text, lang=lang, sentences=content_sentences)

        # Map content sentence perplexities & curvature probs back to full sentence list
        full_sent_ppls: List[float] = [float(ppl_info["perplexity"])] * len(sentences)
        full_sent_curv_probs: List[Optional[float]] = [None] * len(sentences)
        for c_pos, orig_idx in enumerate(content_indices):
            if c_pos < len(ppl_info["sentence_perplexities"]):
                full_sent_ppls[orig_idx] = float(ppl_info["sentence_perplexities"][c_pos])
            if c_pos < len(ppl_info["sentence_curvature_probs"]):
                full_sent_curv_probs[orig_idx] = ppl_info["sentence_curvature_probs"][c_pos]

        prose_mean = float(struct["prose_sent_mean"])
        prose_std = float(struct["prose_sent_std"])
        burstiness_cv = float(struct["prose_burstiness_cv"])
        sent_jumpiness = float(struct["prose_sent_jumpiness"])
        mattr = float(feats[13])
        ai_phrase_rate = float(feats[28])
        human_marker_rate = float(feats[29])
        trans_start_ratio = float(feats[30])

        raw_burst = 0.65 * burstiness_cv + 0.35 * sent_jumpiness
        burstiness_score = round(float(max(0.0, min(100.0, raw_burst * 115.0))), 1)

        # 3. Document-level Macro AI Probability
        if lang == "en":
            doc_ai_prob, component_scores = self._score_english_doc(
                content_text, feats, struct, ppl_info, bundle
            )
        else:
            doc_ai_prob, component_scores = self._score_indonesian_doc(
                content_text, feats, struct, ppl_info, bundle, len(content_sentences)
            )

        if n_words < 28:
            shrink = 0.58 + 0.42 * (n_words / 28.0)
            doc_ai_prob = float(expit(_clip_logit(doc_ai_prob) * shrink))

        # 4. Per-sentence AI Scoring (preserving neutral headings & bibliography!)
        sentence_results = self._score_sentences(
            sentences=sentences,
            kinds=kinds,
            lang=lang,
            doc_ai_prob=doc_ai_prob,
            sent_ppls=full_sent_ppls,
            sent_curv_probs=full_sent_curv_probs,
            bundle=bundle,
        )

        # 5. Proportional Document AI % Calibration (handles both pure & mixed AI+Human docs!)
        scored_sents = [s for s in sentence_results if s["is_scored"]]
        if not scored_sents:
            scored_sents = sentence_results

        total_scored_words = sum(max(1, s["word_count"]) for s in scored_sents) or 1
        weighted_sent_prob = (
            sum(s["ai_probability"] * max(1, s["word_count"]) for s in scored_sents) / total_scored_words
        )

        if len(scored_sents) >= 4 and total_scored_words >= 65:
            s_probs = np.array([s["ai_probability"] for s in scored_sents], dtype=np.float32)
            sent_spread = float(np.std(s_probs))
            has_both_poles = (float(np.max(s_probs)) >= 0.62) and (float(np.min(s_probs)) <= 0.38)
            # High inter-sentence spread or clear human+AI poles indicates a Mixed AI + Human document -> use proportional word share!
            if sent_spread >= 0.15 or has_both_poles:
                final_ai_prob = 0.15 * doc_ai_prob + 0.85 * weighted_sent_prob
            else:
                final_ai_prob = 0.56 * doc_ai_prob + 0.44 * weighted_sent_prob
        else:
            final_ai_prob = 0.68 * doc_ai_prob + 0.32 * weighted_sent_prob

        final_ai_prob = float(np.clip(final_ai_prob, 0.005, 0.995))
        ai_pct = round(final_ai_prob * 100.0, 1)
        human_pct = round(100.0 - ai_pct, 1)

        ai_words = sum(s["word_count"] for s in scored_sents if s["label"] == "ai")
        mixed_words = sum(s["word_count"] for s in scored_sents if s["label"] == "mixed")
        human_words = sum(s["word_count"] for s in scored_sents if s["label"] == "human")

        breakdown = {
            "ai_sentences_pct": round(100.0 * ai_words / total_scored_words, 1),
            "mixed_sentences_pct": round(100.0 * mixed_words / total_scored_words, 1),
            "human_sentences_pct": round(100.0 * human_words / total_scored_words, 1),
            "ai_sentence_count": sum(1 for s in scored_sents if s["label"] == "ai"),
            "mixed_sentence_count": sum(1 for s in scored_sents if s["label"] == "mixed"),
            "human_sentence_count": sum(1 for s in scored_sents if s["label"] == "human"),
            "neutral_structure_count": sum(1 for s in sentence_results if not s["is_scored"]),
        }

        if ai_pct >= 70.0:
            verdict = "Dominan Bahasa AI"
            verdict_code = "ai"
            confidence = "Tinggi" if (ai_pct >= 84.0 and n_words >= 35) else "Sedang"
        elif ai_pct >= 38.0:
            verdict = "Campuran (AI & Human)"
            verdict_code = "mixed"
            confidence = "Tinggi" if n_words >= 75 else "Sedang"
        else:
            verdict = "Dominan Tulisan Manusia (Human)"
            verdict_code = "human"
            confidence = "Tinggi" if (ai_pct <= 20.0 and n_words >= 35) else "Sedang"

        signals = self._build_explanations(
            lang=lang,
            ai_pct=ai_pct,
            ppl_info=ppl_info,
            struct=struct,
            burstiness_cv=burstiness_cv,
            burstiness_score=burstiness_score,
            ai_phrase_rate=ai_phrase_rate,
            human_marker_rate=human_marker_rate,
            trans_start_ratio=trans_start_ratio,
            mattr=mattr,
            cleaned_text=content_text,
        )

        ppl_val = float(ppl_info["perplexity"])
        curv_norm = float(ppl_info.get("curvature_norm", 0.0))
        gltr = ppl_info.get("gltr", {"top10_pct": 55.0, "top100_pct": 25.0, "top1000_pct": 14.0, "tail_pct": 6.0})

        return {
            "ai_percentage": ai_pct,
            "human_percentage": human_pct,
            "verdict": verdict,
            "verdict_code": verdict_code,
            "confidence": confidence,
            "language": "Bahasa Indonesia" if lang == "id" else "English",
            "language_code": lang,
            "stats": {
                "word_count": n_words,
                "char_count": len(cleaned),
                "sentence_count": len(scored_sents),
                "total_segments": len(sentences),
                "avg_sentence_words": round(prose_mean, 1),
                "sentence_length_std": round(prose_std, 1),
            },
            "metrics": {
                "perplexity": ppl_val,
                "perplexity_status": (
                    "Rendah (Urutan Token Sangat Mudah Ditebak LLM)"
                    if ppl_val < 22.0
                    else ("Sedang" if ppl_val < 38.0 else "Tinggi (Pilihan Kata Organik Khas Manusia)")
                ),
                "burstiness_cv": round(burstiness_cv, 3),
                "burstiness_score": burstiness_score,
                "burstiness_status": (
                    "Rendah (Panjang Kalimat Rata / Khas AI)"
                    if burstiness_score < 38
                    else ("Sedang" if burstiness_score < 58 else "Tinggi (Ritme Kalimat Variatif / Khas Human)")
                ),
                "curvature_norm": round(curv_norm, 3),
                "lpr": round(float(ppl_info.get("lpr", 0.85)), 3),
                "gltr": gltr,
                "lexical_diversity": round(mattr * 100.0, 1),
                "perplexity_engine": ppl_info["engine"],
            },
            "component_scores": component_scores,
            "breakdown": breakdown,
            "signals": signals,
            "sentences": sentence_results,
        }

    def _score_english_doc(
        self,
        text: str,
        feats: np.ndarray,
        struct: Dict[str, object],
        ppl_info: Dict[str, object],
        bundle: dict,
    ) -> tuple[float, Dict[str, float]]:
        pw = float(np.clip(bundle["clf_word"].predict_proba(bundle["tfidf_word"].transform([text]))[0, 1], 0.02, 0.98))
        pc = float(np.clip(bundle["clf_char"].predict_proba(bundle["tfidf_char"].transform([text]))[0, 1], 0.02, 0.98))
        ps = float(bundle["lgbm_stylo_full"].predict_proba(feats.reshape(1, -1))[0, 1])

        X_meta = np.array([[_clip_logit(pw), _clip_logit(pc), _clip_logit(ps), float(feats[0])]])
        p_parquet = float(bundle["meta_en"].predict_proba(X_meta)[0, 1])
        p_curv = float(ppl_info["ai_perplexity_signal"])

        # Structural & RLHF Discourse score
        burst_cv = float(struct["prose_burstiness_cv"])
        short_sent = float(struct["prose_short_sent_ratio"])
        colon_ratio = float(struct["colon_list_ratio"])
        bold_cnt = int(struct["markdown_bold_count"])
        contraction_rate = float(feats[25])
        ai_phrase_rate = float(feats[28])
        human_rate = float(feats[29])
        trans_start = float(feats[30])

        z_struct = -0.30
        z_struct += min(2.2, 0.90 * ai_phrase_rate)
        z_struct += min(1.3, 2.00 * trans_start)
        z_struct += min(2.0, 3.80 * colon_ratio + 0.20 * min(bold_cnt, 6))
        z_struct += min(0.65, 1.65 * max(0.0, 0.38 - burst_cv))
        if short_sent == 0.0 and int(struct["prose_count"]) >= 4:
            z_struct += 0.22
        z_struct -= min(2.0, 0.85 * human_rate)
        z_struct -= min(0.9, 0.38 * contraction_rate)
        if burst_cv > 0.50:
            z_struct -= min(1.3, 2.00 * (burst_cv - 0.50))
        p_rlhf = float(expit(z_struct))

        # Dual-LM Neural Forensics (Qwen2.5 + distilgpt2 = 72%) + RLHF Structure/Parquet Ensemble (28%)
        # Prevent historical IvyPanda essay overlap in Parquet model from vetoing strong neural curvature
        p_parquet_eff = max(p_parquet, 0.35) if p_curv >= 0.68 else p_parquet
        p_aux = max(p_parquet_eff, p_rlhf) if (colon_ratio >= 0.25 or ai_phrase_rate >= 0.8) else (0.45 * p_parquet_eff + 0.55 * p_rlhf)
        if colon_ratio >= 0.45 and p_rlhf >= 0.75:
            combined_logit = 0.25 * _clip_logit(p_curv) + 0.75 * _clip_logit(p_rlhf)
        elif colon_ratio >= 0.30 and p_rlhf >= 0.55:
            combined_logit = 0.50 * _clip_logit(p_curv) + 0.50 * _clip_logit(p_rlhf)
        else:
            combined_logit = (
                0.68 * _clip_logit(p_curv)
                + 0.20 * _clip_logit(p_rlhf)
                + 0.12 * _clip_logit(p_aux)
            )

        components = {
            "fast_detectgpt_curvature": round(p_curv * 100, 1),
            "stylometric_lgbm_model": round(ps * 100, 1),
            "parquet_ensemble_model": round(p_parquet * 100, 1),
            "rlhf_structure_model": round(p_rlhf * 100, 1),
        }
        return float(expit(combined_logit)), components

    def _score_indonesian_doc(
        self,
        text: str,
        feats: np.ndarray,
        struct: Dict[str, object],
        ppl_info: Dict[str, object],
        bundle: dict,
        n_sents: int,
    ) -> tuple[float, Dict[str, float]]:
        n_univ = len(UNIVERSAL_FEATURE_NAMES)
        p_univ = float(bundle["lgbm_stylo_univ"].predict_proba(feats[:n_univ].reshape(1, -1))[0, 1])
        p_curv = float(ppl_info["ai_perplexity_signal"])
        has_neural = bool(ppl_info.get("has_neural_curvature", False))

        # Calibrated Indonesian Structure & Discourse Scorer (UNBIASED on formal academic register!)
        burst_cv = float(struct["prose_burstiness_cv"])
        sent_jump = float(struct["prose_sent_jumpiness"])
        short_sent = float(struct["prose_short_sent_ratio"])
        colon_ratio = float(struct["colon_list_ratio"])
        bold_cnt = int(struct["markdown_bold_count"])
        question_exclam = float(feats[19] + feats[20])
        ai_phrase_rate = float(feats[28])
        human_marker_rate = float(feats[29])
        trans_start_ratio = float(feats[30])

        # Neutral baseline (-0.25) and capped burstiness penalty so human journalism with 4 even sentences is NOT falsely flagged!
        z_id = -0.25
        z_id += min(2.4, 0.92 * ai_phrase_rate)
        z_id += min(1.4, 2.15 * trans_start_ratio)
        z_id += min(1.9, 3.60 * colon_ratio + 0.20 * min(bold_cnt, 6))
        if n_sents >= 3:
            z_id += min(0.55, 1.55 * max(0.0, 0.36 - burst_cv))
            z_id += min(0.30, 0.80 * max(0.0, 0.32 - sent_jump))
            if burst_cv > 0.49:
                z_id -= min(1.35, 2.05 * (burst_cv - 0.49))

        z_id -= min(2.3, 0.82 * human_marker_rate)
        if question_exclam > 0.45:
            z_id -= min(0.65, 0.30 * question_exclam)

        p_id_struct = float(expit(z_id))

        if has_neural:
            # Primary driver: Qwen2.5 Multilingual Token Probability Forensics (72%)
            # + Indonesian Discourse & Structure (18%) + Parquet Universal Burstiness LightGBM (10%)
            combined_logit = (
                0.72 * _clip_logit(p_curv)
                + 0.18 * _clip_logit(p_id_struct)
                + 0.10 * _clip_logit(p_univ)
            )
        else:
            combined_logit = (
                0.52 * _clip_logit(p_id_struct)
                + 0.32 * _clip_logit(p_univ)
                + 0.16 * _clip_logit(p_curv)
            )

        return float(expit(combined_logit)), {
            "fast_detectgpt_curvature": round(p_curv * 100, 1),
            "indonesian_discourse_structure": round(p_id_struct * 100, 1),
            "universal_burstiness_lgbm": round(p_univ * 100, 1),
        }

    def _score_sentences(
        self,
        sentences: List[str],
        kinds: List[str],
        lang: str,
        doc_ai_prob: float,
        sent_ppls: List[float],
        sent_curv_probs: List[Optional[float]],
        bundle: dict,
    ) -> List[Dict[str, object]]:
        n = len(sentences)
        if n == 0:
            return []

        windows = []
        for i in range(n):
            parts = [sentences[i], sentences[i]]
            if i > 0 and kinds[i - 1] in ("prose", "colon_list"):
                parts.append(sentences[i - 1])
            if i + 1 < n and kinds[i + 1] in ("prose", "colon_list"):
                parts.append(sentences[i + 1])
            windows.append(" ".join(parts))

        # Smooth per-sentence neural curvature ONLY for very short (<10 word) sentences so paragraph boundaries stay sharp!
        smoothed_curv: List[Optional[float]] = [None] * n
        for i in range(n):
            cp = sent_curv_probs[i]
            if cp is None:
                continue
            wc_i = len(RE_WORDS.findall(sentences[i]))
            if wc_i >= 10:
                smoothed_curv[i] = float(cp)
            else:
                vals = [cp, cp]
                if i > 0 and sent_curv_probs[i - 1] is not None and kinds[i - 1] in ("prose", "colon_list"):
                    vals.append(float(sent_curv_probs[i - 1]))
                if i + 1 < n and sent_curv_probs[i + 1] is not None and kinds[i + 1] in ("prose", "colon_list"):
                    vals.append(float(sent_curv_probs[i + 1]))
                smoothed_curv[i] = float(np.mean(vals))

        mbert_sent_probs: Optional[np.ndarray] = None

        if lang == "en":
            Xw = bundle["tfidf_word"].transform(windows)
            pw_win = bundle["clf_word"].predict_proba(Xw)[:, 1]
            Xc = bundle["tfidf_char"].transform(sentences)
            pc_sent = bundle["clf_char"].predict_proba(Xc)[:, 1]
            parquet_lex = 0.62 * pw_win + 0.38 * pc_sent

            # Combine Parquet lexical signal with modern RLHF English discourse & colon-list structure
            # so historical IvyPanda essay vocabulary in Parquet shard 0 never masks ChatGPT/Claude sentences!
            lex_local = np.zeros(n, dtype=np.float32)
            en_rlhf_verbs = (
                "play a crucial role", "plays a crucial role", "play a vital role", "plays a vital role",
                "allow ", "allows ", "enable ", "enables ", "ensure ", "ensures ", "foster", "empower",
                "optimize", "optimizing", "enhance", "enhancing", "facilitate", "streamline", "resilient",
                "sustainable", "predictable", "dynamically", "seamlessly", "automatically adjust",
            )
            hum_en_set = set(EN_HUMAN_MARKERS)
            for i, s in enumerate(sentences):
                low = s.lower()
                ws = [w.lower() for w in RE_WORDS.findall(s)]
                wc = max(1, len(ws))
                ai_h = sum(1 for p in EN_AI_PHRASES if p in low) + 0.55 * sum(1 for v in en_rlhf_verbs if v in low)
                hu_h = sum(1 for p in hum_en_set if p in low) + sum(1 for w in ws if "'" in w and not w.endswith("'s"))
                has_concrete_num = any(ch.isdigit() for ch in s) and kinds[i] != "colon_list"
                z = -0.20 + 0.85 * ai_h - 0.75 * hu_h - (0.35 if has_concrete_num else 0.0)
                if kinds[i] == "colon_list":
                    z += 1.05
                elif 14 <= wc <= 26 and "?" not in s and "!" not in s and "—" not in s:
                    z += 0.22
                elif wc <= 7 or wc >= 38:
                    z -= 0.28
                rlhf_p = float(expit(z))
                lex_local[i] = max(float(parquet_lex[i]), rlhf_p) if (ai_h >= 0.5 or kinds[i] == "colon_list") else (0.45 * float(parquet_lex[i]) + 0.55 * rlhf_p)
        else:
            lex_local = np.zeros(n, dtype=np.float32)
            hum_set = set(ID_HUMAN_MARKERS)
            for i, s in enumerate(sentences):
                low = s.lower()
                ws = [w.lower() for w in RE_WORDS.findall(s)]
                wc = max(1, len(ws))
                ai_h = sum(1 for p in ID_AI_PHRASES if p in low)
                hu_h = sum(1 for w in ws if w in hum_set)
                z = -0.15 + 0.85 * ai_h - 0.90 * hu_h
                if kinds[i] == "colon_list":
                    z += 0.75
                elif 15 <= wc <= 26 and "," in s and "?" not in s and "!" not in s:
                    z += 0.18
                elif wc <= 7 or wc >= 38:
                    z -= 0.25
                lex_local[i] = float(expit(z))

        results = []
        phrases_check = ID_AI_PHRASES if lang == "id" else EN_AI_PHRASES

        for i, s in enumerate(sentences):
            wc = len(RE_WORDS.findall(s))
            kind = kinds[i]
            sppl = sent_ppls[i] if i < len(sent_ppls) else 40.0

            # Headings and bibliography references are structural, not AI plagiarism!
            if kind in ("heading", "reference"):
                results.append({
                    "index": i,
                    "text": s,
                    "kind": kind,
                    "is_scored": False,
                    "word_count": wc,
                    "ai_probability": 0.0,
                    "ai_percentage": 0.0,
                    "perplexity": sppl,
                    "label": "neutral",
                    "markers": [],
                })
                continue

            low_s = s.lower()
            matched_markers = [p for p in phrases_check if p in low_s]

            if smoothed_curv[i] is not None:
                if kind == "colon_list":
                    # Structured "1. Title: Explanation" bullets have artificially higher raw NLL due to compact nouns;
                    # weight structural/lexical RLHF pattern strongly alongside curvature
                    local_evidence = 0.38 * float(smoothed_curv[i]) + 0.62 * float(lex_local[i])
                elif len(matched_markers) >= 1 and float(lex_local[i]) >= 0.62:
                    # Sentence with explicit LLM transition clichés inside a mixed document (where prior paragraph KV context shifts curvature)
                    local_evidence = 0.45 * float(smoothed_curv[i]) + 0.55 * float(lex_local[i])
                else:
                    local_evidence = 0.76 * float(smoothed_curv[i]) + 0.24 * float(lex_local[i])
            else:
                ppl_mid = 54.0 if lang == "en" else 36.0
                ppl_sig = 1.0 / (1.0 + math.exp((sppl - ppl_mid) / 10.5))
                local_evidence = 0.70 * float(lex_local[i]) + 0.30 * ppl_sig

            if kind == "colon_list":
                local_evidence = min(0.97, local_evidence + 0.16)
            if matched_markers:
                local_evidence = min(0.98, local_evidence + 0.10 * len(matched_markers))

            # 90% local sentence evidence + 10% document prior -> preserves sharp human vs AI separation in mixed docs!
            raw_p = 0.90 * local_evidence + 0.10 * doc_ai_prob
            p_clamped = round(float(np.clip(raw_p, 0.01, 0.99)), 4)
            pct = round(p_clamped * 100.0, 1)

            if pct >= 64.0:
                lbl = "ai"
            elif pct >= 38.0:
                lbl = "mixed"
            else:
                lbl = "human"

            results.append({
                "index": i,
                "text": s,
                "kind": kind,
                "is_scored": True,
                "word_count": wc,
                "ai_probability": p_clamped,
                "ai_percentage": pct,
                "perplexity": sppl,
                "label": lbl,
                "markers": matched_markers[:3],
            })
        return results

    def _build_explanations(
        self,
        lang: str,
        ai_pct: float,
        ppl_info: Dict[str, object],
        struct: Dict[str, object],
        burstiness_cv: float,
        burstiness_score: float,
        ai_phrase_rate: float,
        human_marker_rate: float,
        trans_start_ratio: float,
        mattr: float,
        cleaned_text: str,
    ) -> List[Dict[str, str]]:
        signals: List[Dict[str, str]] = []
        low = cleaned_text.lower()
        phrase_list = ID_AI_PHRASES if lang == "id" else EN_AI_PHRASES
        found_phrases = [p for p in phrase_list if p in low][:5]

        has_neural = bool(ppl_info.get("has_neural_curvature", False))
        curv_n = float(ppl_info.get("curvature_norm", 0.0))
        lpr = float(ppl_info.get("lpr", 0.85))
        gltr = ppl_info.get("gltr", {})
        top10_pct = float(gltr.get("top10_pct", 55.0))
        tail_pct = float(gltr.get("tail_pct", 6.0))

        # 1. Fast-DetectGPT Token Probability & GLTR Forensics
        ppl_val = float(ppl_info.get("perplexity", 35.0))
        if has_neural:
            if ppl_val <= 22.0 or (top10_pct >= 68.0 and tail_pct <= 3.2):
                signals.append({
                    "type": "ai",
                    "title": "Peluang Kata Sangat Mudah Ditebak LLM (GLTR & Perplexity)",
                    "detail": (
                        f"{top10_pct:.1f}% kata berada di Top-10 prediksi model neural (Perplexity {ppl_val:.1f}) "
                        f"dan hanya {tail_pct:.1f}% diksi unik di luar ranking 1.000—sidik jari probabilitas khas AI."
                    ),
                })
            elif ppl_val >= 28.0 or tail_pct >= 3.5:
                signals.append({
                    "type": "human",
                    "title": "Distribusi Pilihan Kata Organik (Lolos Uji Neural Token Rank)",
                    "detail": (
                        f"Perplexity neural mencapai {ppl_val:.1f} (Top-10 hanya {top10_pct:.1f}%, diksi kejutan {tail_pct:.1f}%), "
                        f"menunjukkan variasi diksi otentik manusia."
                    ),
                })

        # 2. Prose-only Burstiness
        if burstiness_score < 38:
            signals.append({
                "type": "ai",
                "title": "Burstiness Kalimat Rendah (Ritme Seragam)",
                "detail": f"Skor Burstiness prosa {burstiness_score}/100 (CV={burstiness_cv:.2f}). Panjang kalimat isi sangat seragam.",
            })
        elif burstiness_score >= 56:
            signals.append({
                "type": "human",
                "title": "Burstiness Tinggi (Variasi Kalimat Alami)",
                "detail": f"Skor Burstiness prosa {burstiness_score}/100 (CV={burstiness_cv:.2f}). Variasi kalimat pendek dan panjang mengalir dinamis.",
            })

        # 3. Structural LLM list formatting
        colon_cnt = int(struct.get("colon_list_count", 0))
        if colon_cnt >= 2:
            signals.append({
                "type": "ai",
                "title": "Format Poin 'Judul: Penjelasan' Khas AI",
                "detail": f"Ditemukan {colon_cnt} butir poin berpola 'Subjudul: Penjelasan' yang sangat sering dihasilkan ChatGPT/Gemini.",
            })

        # 4. Discourse clichés
        if found_phrases:
            joined = ", ".join(f'"{p.rstrip(",")}"' for p in found_phrases[:4])
            signals.append({
                "type": "ai",
                "title": "Konektor & Frasa Template LLM Terdeteksi",
                "detail": f"Ditemukan frasa transisi khas model bahasa seperti {joined}.",
            })

        # 5. Structure exclusion transparency
        excluded = int(struct.get("heading_count", 0)) + int(struct.get("reference_count", 0))
        if excluded > 0:
            signals.append({
                "type": "neutral",
                "title": "Judul & Daftar Pustaka Dikecualikan Otomatis",
                "detail": f"{excluded} baris judul/subbab/referensi diabaikan dari penalti agar skor fokus murni pada kalimat isi.",
            })

        return signals


detector_engine = AIDetectorEngine()
