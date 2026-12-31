"""
Neural AI Detection & Token Probability Forensics Engine (100% Local / Offline):
1. Multilingual Fast-DetectGPT Conditional Probability Curvature (ICLR 2024),
   Log-Perplexity-to-Entropy Ratio (LPR / Binoculars-style), and GLTR Token Rank
   Distribution (Top-10 / Top-100 / >1000 ranks) powered by local Qwen2.5-Instruct GGUF
   via `llama_cpp` (`logits_all=True`) — works natively on Bahasa Indonesia & English!
2. Secondary English Fast-DetectGPT Curvature & GLTR via locally cached `distilgpt2`.
3. Fine-tuned `ModernBERT` Neural Sequence Classifier (`rasbt/ai-text-detector-modernbert`,
   8,192-token context window with temperature calibration) for modern English LLM prose.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import expit

RE_STRIP_LIST_HEADER = re.compile(
    r"^(?:[-•*▪◦]|\d+[.)]|[a-zA-Z][.)])\s*(?:\*{1,2}[^*:\n]{2,55}\*{1,2}|[A-ZÀ-ÖØ-Þ][^:\n.!?]{2,45})\s*:\s+"
)
RE_STRIP_SIMPLE_BULLET = re.compile(r"^(?:[-•*▪◦]|\d+[.)])\s+")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(ROOT_DIR, "models")

GGUF_CANDIDATES = [
    ("qwen2.5-3b-instruct-q4_k_m.gguf", "Qwen2.5-3B-Instruct (GGUF)"),
    ("qwen2.5-1.5b-instruct-q4_k_m.gguf", "Qwen2.5-1.5B-Instruct (GGUF)"),
    ("qwen2.5-0.5b-instruct-q4_k_m.gguf", "Qwen2.5-0.5B-Instruct (GGUF)"),
]

MODERNBERT_DIR = os.path.join(MODELS_DIR, "modernbert-ai-detector")


def resolve_best_gguf() -> Tuple[Optional[str], str]:
    for fname, label in GGUF_CANDIDATES:
        p = os.path.join(MODELS_DIR, fname)
        if os.path.exists(p) and os.path.getsize(p) > 300_000_000:
            return p, label
    return None, "Belum Terpasang"


def _compute_curvature_and_gltr_from_logits(
    logits_2d: np.ndarray,
    target_ids: np.ndarray,
    chunk_size: int = 64,
) -> Dict[str, np.ndarray]:
    """
    Memory-safe, exact float32 chunked computation of per-token:
    - ell: actual token log-probability log P(x_t | x_<t)
    - mu: expected log-probability sum_v P(v) log P(v) = -H_t
    - var: conditional variance sum_v P(v) (log P(v) - mu)^2
    - ranks: exact 1-based vocabulary rank of actual token x_t
    """
    n_tok = len(target_ids)
    ell_all = np.empty(n_tok, dtype=np.float32)
    mu_all = np.empty(n_tok, dtype=np.float32)
    var_all = np.empty(n_tok, dtype=np.float32)
    ranks_all = np.empty(n_tok, dtype=np.int32)

    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        b = end - start
        L = np.asarray(logits_2d[start:end], dtype=np.float32)
        t_ids = target_ids[start:end]

        t_logits = L[np.arange(b), t_ids]
        ranks_all[start:end] = 1 + np.sum(L > t_logits[:, None], axis=1)

        max_L = np.max(L, axis=1, keepdims=True)
        shifted = L - max_L
        P = np.exp(shifted)
        sum_exp = np.sum(P, axis=1, keepdims=True)
        log_Z = np.log(np.maximum(sum_exp, 1e-12))
        P /= np.maximum(sum_exp, 1e-12)  # In-place normalization -> zero extra allocation

        ell = t_logits - max_L[:, 0] - log_Z[:, 0]
        mu = np.sum(P * shifted, axis=1) - log_Z[:, 0]
        center = mu[:, None] + log_Z
        var = np.sum(P * np.square(shifted - center), axis=1)

        ell_all[start:end] = ell
        mu_all[start:end] = mu
        var_all[start:end] = np.maximum(var, 1e-6)

    return {
        "ell": ell_all,
        "mu": mu_all,
        "var": var_all,
        "ranks": ranks_all,
    }


def _summarize_token_arrays(
    ell: np.ndarray,
    mu: np.ndarray,
    var: np.ndarray,
    ranks: np.ndarray,
) -> Dict[str, float]:
    n = len(ell)
    if n < 2:
        return {
            "n_tokens": int(n),
            "perplexity": 35.0,
            "entropy": 3.2,
            "lpr": 0.90,
            "curvature_raw": 0.0,
            "curvature_norm": 0.0,
            "mean_log_rank": 2.2,
            "gltr_top10": 0.55,
            "gltr_top100": 0.82,
            "gltr_top1000": 0.94,
            "gltr_tail": 0.06,
        }

    mean_nll = float(-np.mean(ell))
    mean_ent = float(-np.mean(mu))
    ppl = float(math.exp(min(mean_nll, 9.0)))
    lpr = mean_nll / max(mean_ent, 0.25)

    diff_sum = float(np.sum(ell - mu))
    std_total = float(math.sqrt(float(np.sum(var)) + 1e-6))
    # Classic Fast-DetectGPT statistic S(x)
    curv_raw = diff_sum / std_total
    # Length-invariant normalized curvature d_bar(x) = S(x) / sqrt(N)
    curv_norm = curv_raw / math.sqrt(n)

    log_ranks = np.log(np.maximum(ranks.astype(np.float32), 1.0))
    mean_log_rank = float(np.mean(log_ranks))

    top10 = float(np.mean(ranks <= 10))
    top100 = float(np.mean(ranks <= 100))
    top1000 = float(np.mean(ranks <= 1000))
    tail = float(np.mean(ranks > 1000))

    return {
        "n_tokens": int(n),
        "perplexity": round(ppl, 2),
        "entropy": round(mean_ent, 3),
        "lpr": round(lpr, 4),
        "curvature_raw": round(curv_raw, 4),
        "curvature_norm": round(curv_norm, 4),
        "mean_log_rank": round(mean_log_rank, 4),
        "gltr_top10": round(top10, 4),
        "gltr_top100": round(top100, 4),
        "gltr_top1000": round(top1000, 4),
        "gltr_tail": round(tail, 4),
    }


class SharedQwenGGUF:
    """
    Thread-safe singleton managing local Qwen2.5-Instruct GGUF for BOTH:
    1. Fast-DetectGPT Token Probability Curvature & GLTR Forensics (`score_document`)
    2. Local Neural Chat Completion Rewriting (`chat_complete`)
    """

    N_CTX = 1280

    def __init__(self):
        self._lock = threading.Lock()
        self._llm = None
        self._loaded_path: Optional[str] = None
        self._loaded_label: str = "Belum Terpasang"
        self._load_error: Optional[str] = None

    def is_available(self) -> bool:
        p, _ = resolve_best_gguf()
        return p is not None

    def get_status(self) -> Dict[str, object]:
        p, label = resolve_best_gguf()
        return {
            "available": p is not None,
            "loaded": self._llm is not None,
            "model_name": label,
            "model_path": p,
            "error": self._load_error,
        }

    def _ensure_loaded_locked(self):
        p, label = resolve_best_gguf()
        if p is None:
            return None
        if self._llm is not None and self._loaded_path == p:
            return self._llm
        try:
            from llama_cpp import Llama

            n_threads = min(12, max(4, (os.cpu_count() or 8) - 2))
            self._llm = Llama(
                model_path=p,
                n_ctx=self.N_CTX,
                n_batch=512,
                n_threads=n_threads,
                n_threads_batch=n_threads,
                logits_all=True,
                verbose=False,
            )
            self._loaded_path = p
            self._loaded_label = label
            self._load_error = None
            return self._llm
        except Exception as exc:
            self._load_error = str(exc)
            return None

    def score_text_and_sentences(
        self,
        sentences: List[str],
        max_tokens: int = 820,
    ) -> Optional[Dict[str, object]]:
        """
        Tokenize sentences sequentially so each sentence maps to an exact token span,
        run ONE single forward pass (`llm.eval`), and return document + per-sentence
        Fast-DetectGPT curvature, LPR, Perplexity, and GLTR rank metrics!
        """
        if not sentences:
            return None

        with self._lock:
            llm = self._ensure_loaded_locked()
            if llm is None:
                return None

            all_tokens: List[int] = []
            bos = llm.token_bos()
            if bos is not None and bos >= 0:
                all_tokens.append(bos)

            sent_spans: List[Tuple[int, int]] = []
            for idx, sent in enumerate(sentences):
                clean_s = RE_STRIP_LIST_HEADER.sub("", sent.strip())
                clean_s = RE_STRIP_SIMPLE_BULLET.sub("", clean_s).strip() or sent.strip()
                prefix = "" if idx == 0 else " "
                raw_bytes = (prefix + clean_s).encode("utf-8", errors="ignore")
                toks = llm.tokenize(raw_bytes, add_bos=False, special=False)
                if not toks:
                    sent_spans.append((len(all_tokens), len(all_tokens)))
                    continue
                start_t = len(all_tokens)
                remaining = max_tokens - start_t
                if remaining <= 2:
                    sent_spans.append((start_t, start_t))
                    continue
                take = toks[:remaining]
                all_tokens.extend(take)
                sent_spans.append((start_t, len(all_tokens)))

            if len(all_tokens) < 6:
                return None

            llm.reset()
            llm.eval(all_tokens)
            n_eval = len(all_tokens) - 1
            logits_view = llm.scores[:n_eval, :]
            targets = np.array(all_tokens[1:], dtype=np.int64)
            tok_stats = _compute_curvature_and_gltr_from_logits(logits_view, targets)

        doc_summary = _summarize_token_arrays(
            tok_stats["ell"], tok_stats["mu"], tok_stats["var"], tok_stats["ranks"]
        )

        # Map each sentence span [t_start, t_end) -> target prediction indices [max(0, t_start-1), t_end-1)
        sent_metrics: List[Optional[Dict[str, float]]] = []
        for (t_start, t_end) in sent_spans:
            p_start = max(0, t_start - 1)
            p_end = max(p_start, t_end - 1)
            if p_end - p_start < 3:
                sent_metrics.append(None)
            else:
                sm = _summarize_token_arrays(
                    tok_stats["ell"][p_start:p_end],
                    tok_stats["mu"][p_start:p_end],
                    tok_stats["var"][p_start:p_end],
                    tok_stats["ranks"][p_start:p_end],
                )
                sent_metrics.append(sm)

        doc_summary["engine"] = self._loaded_label
        return {
            "doc": doc_summary,
            "sentences": sent_metrics,
        }

    def chat_complete(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 420,
        temperature: float = 0.88,
        top_p: float = 0.92,
        min_p: float = 0.06,
        repeat_penalty: float = 1.15,
        seed: Optional[int] = None,
    ) -> Optional[str]:
        with self._lock:
            llm = self._ensure_loaded_locked()
            if llm is None:
                return None
            llm.reset()
            kwargs = dict(
                messages=messages,
                max_tokens=min(max_tokens, 600),
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                repeat_penalty=repeat_penalty,
            )
            if seed is not None:
                kwargs["seed"] = seed
            resp = llm.create_chat_completion(**kwargs)
            return (resp["choices"][0]["message"]["content"] or "").strip()


class ModernBertDetector:
    """
    Local fine-tuned ModernBERT-base AI Text Classifier (`rasbt/ai-text-detector-modernbert`).
    Supports up to 8,192 tokens with temperature scaling calibration.
    """

    def __init__(self, model_dir: str = MODERNBERT_DIR):
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._temperature: float = 1.0
        self._failed: bool = False

    def is_available(self) -> bool:
        st_path = os.path.join(self.model_dir, "model.safetensors")
        return os.path.exists(st_path) and os.path.getsize(st_path) > 250_000_000

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._failed or not self.is_available():
            return False
        with self._lock:
            if self._model is not None:
                return True
            if not self.is_available():
                return False
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
                from transformers.utils import logging as hf_logging

                hf_logging.set_verbosity_error()
                tok = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
                mdl = AutoModelForSequenceClassification.from_pretrained(
                    self.model_dir,
                    local_files_only=True,
                    attn_implementation="sdpa",
                )
                mdl = mdl.to(dtype=torch.float32)
                mdl.eval()

                det_cfg_path = os.path.join(self.model_dir, "detector-config.json")
                if os.path.exists(det_cfg_path):
                    with open(det_cfg_path, "r", encoding="utf-8") as f:
                        dcfg = json.load(f)
                        self._temperature = float(dcfg.get("temperature", 1.0) or 1.0)

                self._tokenizer = tok
                self._model = mdl
                return True
            except Exception:
                self._failed = True
                return False

    def predict_ai_prob(self, text: str, max_length: int = 1536) -> Optional[float]:
        if not text or not self._ensure_loaded():
            return None
        import torch

        enc = self._tokenizer(
            text[:8000],
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        with torch.no_grad():
            logits = self._model(**enc).logits / max(self._temperature, 1e-3)
            probs = torch.softmax(logits, dim=-1)[0].numpy()
        # Label 1 = AI, Label 0 = HUMAN
        return float(probs[1])

    def predict_sentences_batch(self, windows: List[str], batch_size: int = 16) -> Optional[np.ndarray]:
        if not windows or not self._ensure_loaded():
            return None
        import torch

        out_probs: List[float] = []
        for i in range(0, len(windows), batch_size):
            batch = [w[:700] for w in windows[i : i + batch_size]]
            enc = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=192,
            )
            with torch.no_grad():
                logits = self._model(**enc).logits / max(self._temperature, 1e-3)
                probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
            out_probs.extend(float(x) for x in probs)
        return np.array(out_probs, dtype=np.float32)


def curvature_metrics_to_ai_prob(metrics: Dict[str, float], lang: str = "id") -> float:
    """
    Empirically calibrated mapping from Qwen2.5-0.5B-Instruct token forensics
    (Log-Perplexity, GLTR Top-10 & >1000 Tail Token Ranks, Curvature, and LPR)
    to [0..1] AI probability for Bahasa Indonesia & English.

    Empirical measurements on Qwen2.5-0.5B-Instruct:
    - AI prose (ID & EN, even with zero clichés):
        PPL: 9 - 18 (log_ppl: 2.20 - 2.89)
        GLTR Top-10: 71% - 86% | Tail (>1000): 0.5% - 2.4%
        Curvature_norm: -0.05 to -0.22 (ID), -0.08 to -0.26 (EN)
    - Human prose (Formal Skripsi, Academic Engineering, Journalism, Narrative, Casual):
        PPL: 27 - 95+ (log_ppl: 3.30 - 4.55+)
        GLTR Top-10: 48% - 66% | Tail (>1000): 2.3% - 12%+
        Curvature_norm: -0.17 to -0.48
    """
    ppl = float(metrics["perplexity"])
    log_ppl = math.log(max(ppl, 1.5))
    curv_n = float(metrics["curvature_norm"])
    lpr = float(metrics["lpr"])
    top10 = float(metrics["gltr_top10"])
    tail = float(metrics["gltr_tail"])
    n_tok = int(metrics["n_tokens"])

    if lang == "id":
        log_ppl_center = 3.04   # PPL ~ 20.9 midpoint (AI ~12 vs Formal Skripsi ~28.7 vs Journalism ~54)
        top10_center = 0.695    # 69.5% midpoint (AI ~76.5% vs Formal Skripsi ~66.1% vs Journalism ~54%)
        curv_center = -0.165
        lpr_center = 1.135
        tail_center = 0.026
    else:
        log_ppl_center = 3.54   # PPL ~ 34.5 midpoint (AI ~13-24 vs Human Narrative/Academic ~59-77)
        top10_center = 0.648    # 64.8% midpoint (AI ~72-77% vs Human ~55-58%)
        curv_center = -0.330
        lpr_center = 1.260
        tail_center = 0.034

    z = (
        2.95 * (log_ppl_center - log_ppl)
        + 8.20 * (top10 - top10_center)
        + 3.10 * (curv_n - curv_center)
        + 2.40 * (lpr_center - lpr)
        + 11.0 * (tail_center - tail)
    )

    conf_scale = min(1.25, max(0.58, math.sqrt(n_tok / 85.0)))
    return float(expit(z * conf_scale))


shared_qwen = SharedQwenGGUF()
modernbert_detector = ModernBertDetector()
