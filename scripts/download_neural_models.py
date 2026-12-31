"""
Fast 16-stream parallel HTTP Range downloader for:
1. Qwen/Qwen2.5-0.5B-Instruct-GGUF (qwen2.5-0.5b-instruct-q4_k_m.gguf, 491 MB)
   -> Multilingual (Bahasa Indonesia & English) Fast-DetectGPT Curvature, LPR, GLTR Token Ranks,
      AND Neural LLM Rewriting for Humanizer!
2. rasbt/ai-text-detector-modernbert (303 MB)
   -> Fine-tuned ModernBERT-base (8,192-token context) neural AI text classifier!

All files are saved directly in D:\\document_cek_ai\\models\\ (0 bytes written to C:).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

import requests

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
os.makedirs(MODELS_DIR, exist_ok=True)


def download_small_file(url: str, target_path: str):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    if os.path.exists(target_path) and os.path.getsize(target_path) > 0:
        return
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    with open(target_path, "wb") as f:
        f.write(r.content)
    print(f"  Saved {os.path.basename(target_path)} ({len(r.content)/1e3:.1f} KB)", flush=True)


def download_large_parallel(url: str, target_path: str, num_workers: int = 16, chunk_mb: int = 12):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    with requests.get(url, stream=True, timeout=25, headers={"Range": "bytes=0-0"}) as r:
        r.raise_for_status()
        cdn_url = r.url
        cr = r.headers.get("Content-Range", "")
        total_size = int(cr.split("/")[-1]) if "/" in cr else int(r.headers.get("Content-Length", "0"))

    if total_size <= 0:
        raise RuntimeError(f"Could not determine size for {url}")

    if os.path.exists(target_path) and os.path.getsize(target_path) == total_size:
        print(f"Already complete: {target_path} ({total_size/1e6:.1f} MB)", flush=True)
        return

    part_path = target_path + ".part"
    print(f"\nDownloading {os.path.basename(target_path)} ({total_size/1e6:.1f} MB) with {num_workers} streams...", flush=True)
    with open(part_path, "wb") as f:
        f.truncate(total_size)

    part_bytes = chunk_mb * 1024 * 1024
    ranges = [(s, min(s + part_bytes - 1, total_size - 1)) for s in range(0, total_size, part_bytes)]

    t0 = time.time()
    done_bytes = 0
    last_print = t0

    def fetch_slice(rng):
        sb, eb = rng
        for attempt in range(5):
            try:
                with requests.get(cdn_url, headers={"Range": f"bytes={sb}-{eb}"}, stream=True, timeout=45) as resp:
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    buf = bytearray()
                    for blk in resp.iter_content(chunk_size=262144):
                        if blk:
                            buf.extend(blk)
                    exp = eb - sb + 1
                    if len(buf) != exp:
                        raise RuntimeError(f"Incomplete chunk {len(buf)} != {exp}")
                    with open(part_path, "r+b") as fp:
                        fp.seek(sb)
                        fp.write(buf)
                    return exp
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.2 * (attempt + 1))
        return 0

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futs = [pool.submit(fetch_slice, r) for r in ranges]
        for fut in as_completed(futs):
            done_bytes += fut.result()
            now = time.time()
            if now - last_print >= 6.0 or done_bytes == total_size:
                dt = max(0.1, now - t0)
                spd = (done_bytes / 1e6) / dt
                pct = 100.0 * done_bytes / total_size
                eta = ((total_size - done_bytes) / 1e6) / max(0.05, spd)
                print(
                    f"  [{os.path.basename(target_path)}] {done_bytes/1e6:.1f}/{total_size/1e6:.1f} MB "
                    f"({pct:.1f}%) | {spd:.2f} MB/s | ETA {eta:.0f}s",
                    flush=True,
                )
                last_print = now

    if os.path.exists(target_path):
        os.remove(target_path)
    os.replace(part_path, target_path)
    print(f"COMPLETED {os.path.basename(target_path)} in {time.time()-t0:.1f}s!", flush=True)


def main():
    # 1. Multilingual Causal LM (Bahasa Indonesia + English Fast-DetectGPT + GLTR + Humanizer)
    gguf_url = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    gguf_dst = os.path.join(MODELS_DIR, "qwen2.5-0.5b-instruct-q4_k_m.gguf")
    download_large_parallel(gguf_url, gguf_dst, num_workers=16, chunk_mb=10)

    # 2. ModernBERT Neural AI Classifier (8k context, temperature-calibrated)
    mb_dir = os.path.join(MODELS_DIR, "modernbert-ai-detector")
    mb_base = "https://huggingface.co/rasbt/ai-text-detector-modernbert/resolve/main"
    print("\nDownloading ModernBERT AI Detector configs & tokenizer...", flush=True)
    for fn in ["config.json", "detector-config.json", "tokenizer.json", "tokenizer_config.json"]:
        try:
            download_small_file(f"{mb_base}/{fn}", os.path.join(mb_dir, fn))
        except Exception as exc:
            print(f"  Note: optional file {fn}: {exc}", flush=True)

    download_large_parallel(f"{mb_base}/model.safetensors", os.path.join(mb_dir, "model.safetensors"), num_workers=16, chunk_mb=10)
    print("\nALL NEURAL MODELS DOWNLOADED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
