"""
FastAPI Backend for VeriHuman AI (GPTZero-style AI Detector & 100% Local Offline Humanizer).
"""

from __future__ import annotations

import asyncio
import os
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.detector import BUNDLE_PATH, detector_engine
from app.doc_parser import extract_text_from_upload
from app.humanizer import humanizer_engine

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATIC_DIR = os.path.join(ROOT_DIR, "static")

app = FastAPI(
    title="VeriHuman AI — Deteksi AI & Local Humanizer",
    description="Deteksi persentase AI vs Human ala GPTZero + Generate Bahasa Human 100% Offline",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class DetectRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=120_000)


class HumanizeRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=30_000)
    style: Literal["natural", "academic", "casual"] = "natural"
    mode: Literal["auto", "llm", "fast"] = "auto"


DEMO_SAMPLES = [
    {
        "id": "id_ai",
        "title": "Contoh AI (Bahasa Indonesia)",
        "tag": "AI • Indonesia",
        "text": (
            "Di era digital yang semakin berkembang pesat, kecerdasan buatan memainkan peran penting dalam "
            "mentransformasi berbagai sektor kehidupan manusia. Selain itu, teknologi ini memberikan dampak signifikan "
            "terhadap produktivitas kerja secara efektif dan efisien. Lebih lanjut, pemanfaatan sistem otomatis "
            "memungkinkan organisasi untuk mengoptimalkan pengambilan keputusan secara komprehensif.\n\n"
            "Penting untuk dicatat bahwa penerapan kecerdasan buatan tidak hanya menawarkan kemudahan operasional, "
            "tetapi juga menghadirkan tantangan etika yang perlu diperhatikan secara serius. Oleh karena itu, "
            "diperlukan kolaborasi yang erat antara pemerintah, akademisi, dan pelaku industri. Secara keseluruhan, "
            "dapat disimpulkan bahwa integrasi teknologi yang bertanggung jawab merupakan langkah penting menuju "
            "masa depan yang berkelanjutan."
        ),
    },
    {
        "id": "id_human",
        "title": "Contoh Human (Bahasa Indonesia)",
        "tag": "Human • Indonesia",
        "text": (
            "Jujur saja, waktu pertama kali diminta merapikan laporan tahunan kantor minggu lalu, saya sempat mengira "
            "semuanya bakal selesai dalam dua jam. Ternyata meleset jauh. Ada tiga tabel anggaran dari divisi logistik "
            "yang angkanya sama sekali nggak nyambung ketika dicocokkan dengan nota pembelian bulan Oktober.\n\n"
            "Kenapa bisa begitu? Usut punya usut, staf gudang di Surabaya masih mencatat revisi pengiriman lewat chat, "
            "bukan langsung di lembar kerja utama. Walhasil kami harus menelusuri ulang belasan bukti transfer satu per satu "
            "sampai jam sembilan malam—capek banget, tapi setidaknya selisih Rp14 juta itu akhirnya ketemu juga sebelum rapat pagi."
        ),
    },
    {
        "id": "en_ai",
        "title": "Sample AI Essay (English)",
        "tag": "AI • English",
        "text": (
            "In today's fast-paced digital landscape, remote work plays a crucial role in shaping modern organizational "
            "culture and employee productivity. Furthermore, flexible work arrangements allow companies to tap into a "
            "diverse global talent pool while reducing overhead costs associated with traditional office spaces. "
            "Additionally, employees benefit from improved work-life balance because they eliminate daily commuting stress.\n\n"
            "It is important to note that remote collaboration also presents challenges regarding team cohesion and "
            "communication boundaries. Consequently, organizations must implement structured workflows and transparent "
            "management practices to foster engagement. In conclusion, embracing hybrid and remote models ultimately "
            "empowers businesses to build a resilient and sustainable workforce."
        ),
    },
    {
        "id": "en_human",
        "title": "Sample Human Writing (English)",
        "tag": "Human • English",
        "text": (
            "Nobody warned me how loud a cheap espresso machine actually gets at 6:15 in the morning. Mine rattles "
            "so violently on the counter that I have to hold the mug steady with two fingers—otherwise it slowly walks "
            "itself right off the edge.\n\n"
            "Still, I haven't replaced it after four winters. Part of that is stubbornness, sure, though mostly it's "
            "because the corner café down on Fifth Street started charging six bucks for an Americano that tastes faintly "
            "of burnt cardboard. Fifteen seconds of kitchen racket feels like a fair trade."
        ),
    },
    {
        "id": "id_mixed",
        "title": "Contoh Campuran AI+Human (ID)",
        "tag": "Mixed • Indonesia",
        "text": (
            "Waktu rapat evaluasi proyek jembatan desa kemarin sore di balai kecamatan, Pak Camat sempat menegur kontraktor "
            "gara-gara kiriman batu split terlambat empat hari dari jadwal kontrak. Warga RT 04 bahkan terpaksa memasang papan kayu "
            "darurat di atas selokan supaya motor pengangkut sayur tetap bisa lewat tiap subuh.\n\n"
            "Selain itu, pembangunan infrastruktur pedesaan memainkan peran penting dalam meningkatkan konektivitas ekonomi masyarakat secara komprehensif. "
            "Lebih lanjut, pengawasan proyek yang efektif dan efisien memberikan dampak signifikan terhadap kualitas konstruksi jangka panjang. "
            "Oleh karena itu, diperlukan kolaborasi yang erat antara pemerintah daerah dan pemangku kepentingan untuk mewujudkan pembangunan berkelanjutan."
        ),
    },
]


@app.get("/")
async def index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_file):
        raise HTTPException(status_code=404, detail="Frontend index.html belum tersedia.")
    return FileResponse(index_file)


@app.get("/api/status")
async def api_status():
    detector_ready = os.path.exists(BUNDLE_PATH)
    model_info = {}
    if detector_ready:
        try:
            model_info = detector_engine.get_model_info()
        except Exception as exc:
            model_info = {"error": str(exc)}
    return {
        "status": "ok",
        "detector_ready": detector_ready,
        "detector_info": model_info,
        "humanizer": humanizer_engine.get_status(),
    }


@app.get("/api/samples")
async def api_samples():
    return {"samples": DEMO_SAMPLES}


@app.post("/api/detect")
async def api_detect(req: DetectRequest):
    try:
        result = await asyncio.to_thread(detector_engine.analyze, req.text)
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menganalisis teks: {exc}")


@app.post("/api/upload")
async def api_upload(
    file: UploadFile = File(...),
    auto_detect: bool = Form(True),
):
    try:
        raw_bytes = await file.read()
        extracted = await asyncio.to_thread(extract_text_from_upload, file.filename or "document.txt", raw_bytes)
        response = {
            "text": extracted["text"],
            "meta": extracted["meta"],
            "analysis": None,
        }
        if auto_detect:
            response["analysis"] = await asyncio.to_thread(detector_engine.analyze, extracted["text"])
        return response
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memproses dokumen: {exc}")


@app.post("/api/humanize")
async def api_humanize(req: HumanizeRequest):
    try:
        result = await asyncio.to_thread(
            humanizer_engine.humanize,
            req.text,
            req.style,
            req.mode,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal men-generate bahasa human: {exc}")
