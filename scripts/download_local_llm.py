"""
Fast multi-connection parallel HTTP Range downloader for Qwen2.5-3B-Instruct GGUF
directly onto D:\\document_cek_ai\\models\\ (bypasses hf-xet throttling & uses 0 bytes on C:).
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
os.makedirs(MODELS_DIR, exist_ok=True)

DEFAULT_URL = "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"
DEFAULT_FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"


def cleanup_temp_caches():
    for sub in (".cache", ".hf_cache"):
        p = os.path.join(MODELS_DIR, sub)
        if os.path.exists(p):
            shutil.rmtree(p, ignore_errors=True)


def download_parallel(url: str, target_path: str, num_workers: int = 12, chunk_mb: int = 16):
    # Resolve final CDN URL & file size
    with requests.get(url, stream=True, timeout=20, headers={"Range": "bytes=0-0"}) as r:
        r.raise_for_status()
        cdn_url = r.url
        content_range = r.headers.get("Content-Range", "")
        if "/" in content_range:
            total_size = int(content_range.split("/")[-1])
        else:
            total_size = int(r.headers.get("Content-Length", "0"))

    if total_size <= 0:
        raise RuntimeError("Could not determine remote file size for parallel download.")

    if os.path.exists(target_path) and os.path.getsize(target_path) == total_size:
        print(f"Already downloaded: {target_path} ({total_size/1e6:.1f} MB)", flush=True)
        return

    part_path = target_path + ".part"
    print(f"Downloading {total_size/1e6:.1f} MB via {num_workers} parallel streams -> {target_path}", flush=True)

    # Pre-allocate file
    with open(part_path, "wb") as f:
        f.truncate(total_size)

    part_size = chunk_mb * 1024 * 1024
    ranges = []
    for start in range(0, total_size, part_size):
        end = min(start + part_size - 1, total_size - 1)
        ranges.append((start, end))

    t0 = time.time()
    downloaded = 0

    def fetch_range(rng):
        s_byte, e_byte = rng
        for attempt in range(4):
            try:
                headers = {"Range": f"bytes={s_byte}-{e_byte}"}
                with requests.get(cdn_url, headers=headers, stream=True, timeout=45) as resp:
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    buf = bytearray()
                    for blk in resp.iter_content(chunk_size=262144):
                        if blk:
                            buf.extend(blk)
                    expected = e_byte - s_byte + 1
                    if len(buf) != expected:
                        raise RuntimeError(f"Short read {len(buf)} != {expected}")
                    with open(part_path, "r+b") as fp:
                        fp.seek(s_byte)
                        fp.write(buf)
                    return expected
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return 0

    last_log = t0
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = [pool.submit(fetch_range, rng) for rng in ranges]
        for fut in as_completed(futures):
            downloaded += fut.result()
            now = time.time()
            if now - last_log >= 5.0 or downloaded == total_size:
                dt = max(0.1, now - t0)
                speed = (downloaded / 1e6) / dt
                pct = 100.0 * downloaded / total_size
                eta = ((total_size - downloaded) / 1e6) / max(0.05, speed)
                print(
                    f"  Progress: {downloaded/1e6:.1f}/{total_size/1e6:.1f} MB ({pct:.1f}%) "
                    f"| {speed:.2f} MB/s | ETA {eta:.0f}s",
                    flush=True,
                )
                last_log = now

    if os.path.exists(target_path):
        os.remove(target_path)
    os.replace(part_path, target_path)
    print(f"SUCCESS: Saved {target_path} ({total_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    cleanup_temp_caches()
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    fname = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_FILENAME
    download_parallel(url, os.path.join(MODELS_DIR, fname))
