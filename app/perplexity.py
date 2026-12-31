"""
100% Offline Perplexity, Fast-DetectGPT Probability Curvature, & GLTR Forensics Wrapper.
- Primary Multilingual Engine (Bahasa Indonesia & English): `shared_qwen` (Qwen2.5-Instruct GGUF)
  computing exact Fast-DetectGPT curvature, LPR (NLL/Entropy), Perplexity, and GLTR ranks!
- Secondary English Engine: locally cached `distilgpt2` computing exact English Fast-DetectGPT
  curvature, GLTR token ranks, and Perplexity!
- Fallback Statistical Engine if no neural causal LM is available.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
from scipy.special import expit

from app.neural_scorer import (
    RE_STRIP_LIST_HEADER,
    RE_STRIP_SIMPLE_BULLET,
    _compute_curvature_and_gltr_from_logits,
    _summarize_token_arrays,
    curvature_metrics_to_ai_prob,
    shared_qwen,
)
from app.text_utils import ID_AI_PHRASES, ID_HUMAN_MARKERS, ID_STOPWORDS, RE_WORDS

_LOCK = threading.Lock()
_TOKENIZER = None
_MODEL = None
_LOAD_FAILED = False


def _ensure_distilgpt2() -> bool:
    global _TOKENIZER, _MODEL, _LOAD_FAILED
    if _MODEL is not None:
        return True
    if _LOAD_FAILED:
        return False

    with _LOCK:
        if _MODEL is not None:
            return True
        if _LOAD_FAILED:
            return False
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from transformers.utils import logging as hf_logging

            hf_logging.set_verbosity_error()
            try:
                hf_logging.disable_progress_bar()
            except Exception:
                pass

            tok = AutoTokenizer.from_pretrained("distilgpt2", local_files_only=True)
            mdl = AutoModelForCausalLM.from_pretrained("distilgpt2", local_files_only=True)
            mdl.eval()
            torch.set_num_threads(min(8, max(2, (torch.get_num_threads() or 4))))
            _TOKENIZER = tok
            _MODEL = mdl
            return True
        except Exception:
            _LOAD_FAILED = True
            return False


def compute_distilgpt2_curvature(sentences: List[str], max_tokens: int = 768) -> Optional[Dict[str, object]]:
    """Compute exact Fast-DetectGPT Curvature, LPR, GLTR ranks, and per-sentence PPL on distilgpt2."""
    if not sentences or not _ensure_distilgpt2():
        return None

    import torch

    all_ids: List[int] = []
    sent_spans: List[tuple[int, int]] = []
    for idx, s in enumerate(sentences):
        clean_s = RE_STRIP_LIST_HEADER.sub("", s.strip())
        clean_s = RE_STRIP_SIMPLE_BULLET.sub("", clean_s).strip() or s.strip()
        prefix = "" if idx == 0 else " "
        ids = _TOKENIZER.encode(prefix + clean_s, add_special_tokens=False)
        if not ids:
            sent_spans.append((len(all_ids), len(all_ids)))
            continue
        st = len(all_ids)
        rem = max_tokens - st
        if rem <= 2:
            sent_spans.append((st, st))
            continue
        all_ids.extend(ids[:rem])
        sent_spans.append((st, len(all_ids)))

    if len(all_ids) < 6:
        return None

    input_tensor = torch.tensor([all_ids], dtype=torch.long)
    with torch.no_grad():
        logits = _MODEL(input_tensor).logits[0, :-1, :].numpy()
    targets = np.array(all_ids[1:], dtype=np.int64)

    tok_stats = _compute_curvature_and_gltr_from_logits(logits, targets)
    doc_sum = _summarize_token_arrays(
        tok_stats["ell"], tok_stats["mu"], tok_stats["var"], tok_stats["ranks"]
    )

    # Calibrate distilgpt2 log-perplexity + GLTR to AI probability
    log_ppl = math.log(max(doc_sum["perplexity"], 1.5))
    top10 = doc_sum["gltr_top10"]
    tail = doc_sum["gltr_tail"]
    z = (
        2.65 * (3.95 - log_ppl)      # distilgpt2 midpoint PPL ~ 52 (AI ~22-48 vs Human ~65-115)
        + 6.50 * (top10 - 0.56)
        + 8.00 * (0.045 - tail)
    )
    doc_sum["ai_prob"] = round(float(expit(z)), 4)
    doc_sum["engine"] = "distilgpt2-fast-detectgpt"

    sent_list = []
    for (ts, te) in sent_spans:
        ps = max(0, ts - 1)
        pe = max(ps, te - 1)
        if pe - ps < 3:
            sent_list.append(None)
        else:
            sm = _summarize_token_arrays(
                tok_stats["ell"][ps:pe],
                tok_stats["mu"][ps:pe],
                tok_stats["var"][ps:pe],
                tok_stats["ranks"][ps:pe],
            )
            s_lppl = math.log(max(sm["perplexity"], 1.5))
            sz = 2.30 * (3.95 - s_lppl) + 5.50 * (sm["gltr_top10"] - 0.56)
            sm["ai_prob"] = round(float(expit(sz)), 4)
            sent_list.append(sm)

    return {"doc": doc_sum, "sentences": sent_list}


def analyze_perplexity(text: str, lang: str, sentences: Optional[List[str]] = None) -> Dict[str, object]:
    """
    Unified neural probability forensics:
    Runs Qwen2.5 Multilingual Fast-DetectGPT + GLTR (for both Bahasa Indonesia & English!)
    and distilgpt2 Fast-DetectGPT (for English cross-LM verification).
    """
    sents = sentences or [text]
    qwen_res = shared_qwen.score_text_and_sentences(sents) if shared_qwen.is_available() else None
    gpt2_res = compute_distilgpt2_curvature(sents) if lang == "en" else None

    if qwen_res is not None:
        qdoc = qwen_res["doc"]
        q_ai_prob = curvature_metrics_to_ai_prob(qdoc, lang=lang)

        if gpt2_res is not None:
            gdoc = gpt2_res["doc"]
            # Cross-model Binoculars / Dual-LM fusion for English!
            ai_sig = 0.65 * q_ai_prob + 0.35 * float(gdoc["ai_prob"])
            engine_name = f"{qdoc['engine']} + distilgpt2"
        else:
            ai_sig = q_ai_prob
            engine_name = str(qdoc["engine"])

        sent_ppls: List[float] = []
        sent_curv_probs: List[Optional[float]] = []
        for idx, sm in enumerate(qwen_res["sentences"]):
            if sm is not None:
                sent_ppls.append(round(float(sm["perplexity"]), 1))
                sp = curvature_metrics_to_ai_prob(sm, lang=lang)
                if gpt2_res is not None and idx < len(gpt2_res["sentences"]) and gpt2_res["sentences"][idx] is not None:
                    sp = 0.65 * sp + 0.35 * float(gpt2_res["sentences"][idx]["ai_prob"])
                sent_curv_probs.append(round(float(sp), 4))
            else:
                sent_ppls.append(round(float(qdoc["perplexity"]), 1))
                sent_curv_probs.append(None)

        return {
            "perplexity": round(float(qdoc["perplexity"]), 1),
            "entropy": qdoc["entropy"],
            "lpr": qdoc["lpr"],
            "curvature_raw": qdoc["curvature_raw"],
            "curvature_norm": qdoc["curvature_norm"],
            "mean_log_rank": qdoc["mean_log_rank"],
            "gltr": {
                "top10_pct": round(qdoc["gltr_top10"] * 100.0, 1),
                "top100_pct": round(max(0.0, qdoc["gltr_top100"] - qdoc["gltr_top10"]) * 100.0, 1),
                "top1000_pct": round(max(0.0, qdoc["gltr_top1000"] - qdoc["gltr_top100"]) * 100.0, 1),
                "tail_pct": round(qdoc["gltr_tail"] * 100.0, 1),
            },
            "ai_perplexity_signal": round(float(ai_sig), 4),
            "sentence_perplexities": sent_ppls,
            "sentence_curvature_probs": sent_curv_probs,
            "has_neural_curvature": True,
            "engine": engine_name,
        }

    if gpt2_res is not None:
        gdoc = gpt2_res["doc"]
        sent_ppls = [
            round(float(sm["perplexity"]), 1) if sm is not None else round(float(gdoc["perplexity"]), 1)
            for sm in gpt2_res["sentences"]
        ]
        sent_curv_probs = [
            round(float(sm["ai_prob"]), 4) if sm is not None else None
            for sm in gpt2_res["sentences"]
        ]
        return {
            "perplexity": round(float(gdoc["perplexity"]), 1),
            "entropy": gdoc["entropy"],
            "lpr": gdoc["lpr"],
            "curvature_raw": gdoc["curvature_raw"],
            "curvature_norm": gdoc["curvature_norm"],
            "mean_log_rank": gdoc["mean_log_rank"],
            "gltr": {
                "top10_pct": round(gdoc["gltr_top10"] * 100.0, 1),
                "top100_pct": round(max(0.0, gdoc["gltr_top100"] - gdoc["gltr_top10"]) * 100.0, 1),
                "top1000_pct": round(max(0.0, gdoc["gltr_top1000"] - gdoc["gltr_top100"]) * 100.0, 1),
                "tail_pct": round(gdoc["gltr_tail"] * 100.0, 1),
            },
            "ai_perplexity_signal": gdoc["ai_prob"],
            "sentence_perplexities": sent_ppls,
            "sentence_curvature_probs": sent_curv_probs,
            "has_neural_curvature": True,
            "engine": gdoc["engine"],
        }

    # Fallback statistical entropy if neither neural LM is loaded
    return _fallback_statistical(text, sents, lang=lang)


def _fallback_statistical(text: str, sentences: List[str], lang: str) -> Dict[str, object]:
    clean = re.sub(r"\s+", " ", text.lower()[:8000])
    trigrams = Counter(clean[i : i + 3] for i in range(max(1, len(clean) - 2)))
    bigrams = Counter(clean[i : i + 2] for i in range(max(1, len(clean) - 1)))
    total_tri = sum(trigrams.values()) or 1
    cond_H = 0.0
    for tri, c in trigrams.items():
        p_tri = c / total_tri
        p_cond = c / max(1, bigrams[tri[:2]])
        cond_H -= p_tri * math.log2(max(p_cond, 1e-6))

    ppl = round(float(max(14.0, min(120.0, 2.0 ** min(cond_H * 2.3, 6.9)))), 1)
    ai_sig = 1.0 / (1.0 + math.exp((ppl - 37.0) / 8.5))
    return {
        "perplexity": ppl,
        "entropy": round(cond_H, 3),
        "lpr": 0.85,
        "curvature_raw": 0.0,
        "curvature_norm": 0.0,
        "mean_log_rank": 2.4,
        "gltr": {"top10_pct": 58.0, "top100_pct": 24.0, "top1000_pct": 12.0, "tail_pct": 6.0},
        "ai_perplexity_signal": round(float(ai_sig), 4),
        "sentence_perplexities": [ppl for _ in sentences],
        "sentence_curvature_probs": [None for _ in sentences],
        "has_neural_curvature": False,
        "engine": f"statistical-{lang}",
    }
