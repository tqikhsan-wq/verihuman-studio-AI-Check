"""
End-to-end verification tests for VeriHuman Studio:
- English & Bahasa Indonesia AI vs Human detection
- Sentence-level highlighting & Perplexity/Burstiness metrics
- Document upload (.txt & .docx)
- 100% Offline AI Humanizer (both Fast Linguistic mode and Local Qwen2.5-3B GGUF mode)
"""

from __future__ import annotations

import io
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import docx
from fastapi.testclient import TestClient

from app.main import DEMO_SAMPLES, app


def run_all_tests():
    client = TestClient(app)

    # 1. Status endpoint
    r_stat = client.get("/api/status")
    assert r_stat.status_code == 200, r_stat.text
    stat = r_stat.json()
    print("[1/5] /api/status:", stat["detector_ready"], "| Humanizer:", stat["humanizer"]["model_name"])
    assert stat["detector_ready"] is True

    # 2. Indonesian & English AI vs Human detection
    by_id = {s["id"]: s["text"] for s in DEMO_SAMPLES}

    res_id_ai = client.post("/api/detect", json={"text": by_id["id_ai"]}).json()
    res_id_hu = client.post("/api/detect", json={"text": by_id["id_human"]}).json()
    res_en_ai = client.post("/api/detect", json={"text": by_id["en_ai"]}).json()
    res_en_hu = client.post("/api/detect", json={"text": by_id["en_human"]}).json()

    print(f"[2/5] Detection Scores:")
    print(f"  ID AI Sample    -> AI: {res_id_ai['ai_percentage']}% | Human: {res_id_ai['human_percentage']}% | Verdict: {res_id_ai['verdict']}")
    print(f"  ID Human Sample -> AI: {res_id_hu['ai_percentage']}% | Human: {res_id_hu['human_percentage']}% | Verdict: {res_id_hu['verdict']}")
    print(f"  EN AI Sample    -> AI: {res_en_ai['ai_percentage']}% | Human: {res_en_ai['human_percentage']}% | PPL: {res_en_ai['metrics']['perplexity']}")
    print(f"  EN Human Sample -> AI: {res_en_hu['ai_percentage']}% | Human: {res_en_hu['human_percentage']}% | PPL: {res_en_hu['metrics']['perplexity']}")

    assert res_id_ai["ai_percentage"] > 65.0, f"Expected ID AI > 65%, got {res_id_ai['ai_percentage']}"
    assert res_id_hu["human_percentage"] > 65.0, f"Expected ID Human > 65%, got {res_id_hu['human_percentage']}"
    assert res_en_ai["ai_percentage"] > 65.0, f"Expected EN AI > 65%, got {res_en_ai['ai_percentage']}"
    assert res_en_hu["human_percentage"] > 65.0, f"Expected EN Human > 65%, got {res_en_hu['human_percentage']}"
    assert abs(res_id_ai["ai_percentage"] + res_id_ai["human_percentage"] - 100.0) < 0.2
    assert len(res_id_ai["sentences"]) >= 4

    # 3. Document upload (.docx)
    doc = docx.Document()
    doc.add_paragraph(by_id["id_ai"])
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)

    r_up = client.post(
        "/api/upload",
        files={"file": ("laporan_uji.docx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"auto_detect": "true"},
    )
    assert r_up.status_code == 200, r_up.text
    up_data = r_up.json()
    print(f"[3/5] .DOCX Upload OK -> {up_data['meta']['word_count']} words | AI: {up_data['analysis']['ai_percentage']}%")
    assert up_data["analysis"]["ai_percentage"] > 60.0

    # 4. Offline Fast Linguistic Humanizer test (ID & EN)
    r_hum_fast = client.post(
        "/api/humanize",
        json={"text": by_id["id_ai"], "style": "casual", "mode": "fast"},
    )
    assert r_hum_fast.status_code == 200, r_hum_fast.text
    hf = r_hum_fast.json()
    print(
        f"[4a/5] Fast Humanizer (ID) -> Before: {hf['before']['ai_percentage']}% AI "
        f"-> After: {hf['after']['ai_percentage']}% AI ({hf['after']['human_percentage']}% Human)"
    )
    assert hf["after"]["ai_percentage"] < hf["before"]["ai_percentage"], "ID Humanizer must reduce AI percentage!"

    r_hum_en = client.post(
        "/api/humanize",
        json={"text": by_id["en_ai"], "style": "natural", "mode": "fast"},
    )
    assert r_hum_en.status_code == 200, r_hum_en.text
    hfe = r_hum_en.json()
    print(
        f"[4b/5] Fast Humanizer (EN) -> Before: {hfe['before']['ai_percentage']}% AI "
        f"-> After: {hfe['after']['ai_percentage']}% AI ({hfe['after']['human_percentage']}% Human)"
    )
    assert hfe["after"]["ai_percentage"] < hfe["before"]["ai_percentage"], "EN Humanizer must reduce AI percentage!"

    # 5. Offline Local Large Generative GGUF Humanizer test (when 1.5B/3B model is installed)
    if stat["humanizer"].get("generative_llm_ready"):
        r_hum_llm = client.post(
            "/api/humanize",
            json={"text": by_id["id_ai"], "style": "natural", "mode": "llm"},
        )
        assert r_hum_llm.status_code == 200, r_hum_llm.text
        hl = r_hum_llm.json()
        print(
            f"[5/5] Local Qwen2.5-3B Humanizer (ID) ({hl['elapsed_seconds']}s) -> "
            f"Before: {hl['before']['ai_percentage']}% AI -> After: {hl['after']['ai_percentage']}% AI "
            f"({hl['after']['human_percentage']}% Human)\nSample output:\n{hl['humanized_text'][:280]}..."
        )
        assert hl["used_local_llm"] is True
        assert hl["after"]["ai_percentage"] < hl["before"]["ai_percentage"]
    else:
        print("[5/5] Local Qwen2.5-3B GGUF still downloading — skipped LLM test.")

    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
