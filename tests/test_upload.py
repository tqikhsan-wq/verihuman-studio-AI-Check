"""Upload tests: long DOCX and multi-page PDF through /api/upload."""
import io, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import docx
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
para = ("Pengelolaan arus kas yang sehat menjadi fondasi utama bagi stabilitas keuangan usaha kecil dan menengah. "
        "Setiap pemasukan dan pengeluaran perlu dicatat secara sistematis agar pemilik usaha memiliki gambaran akurat. ")

# Long DOCX (~50 paragraphs)
d = docx.Document()
d.add_heading("BAB I PENDAHULUAN", 1)
for _ in range(50):
    d.add_paragraph(para * 2)
buf = io.BytesIO(); d.save(buf)
r = client.post("/api/upload", files={"file": ("long.docx", buf.getvalue())}, data={"auto_detect": "true"})
print("DOCX:", r.status_code, r.json().get("detail") or r.json()["analysis"]["ai_percentage"])
assert r.status_code == 200

# Multi-page PDF built with reportlab if available, else pypdf blank -> expect friendly 400
try:
    from reportlab.pdfgen import canvas
    pb = io.BytesIO(); c = canvas.Canvas(pb)
    for _ in range(3):
        y = 800
        for i in range(30):
            c.drawString(40, y, para[:95]); y -= 20
        c.showPage()
    c.save()
    r = client.post("/api/upload", files={"file": ("long.pdf", pb.getvalue())}, data={"auto_detect": "true"})
    print("PDF:", r.status_code, r.json().get("detail") or r.json()["analysis"]["ai_percentage"])
    assert r.status_code == 200
except ImportError:
    print("reportlab not installed; skipping PDF generation test")

# Old Word .doc must give clear message
r = client.post("/api/upload", files={"file": ("old.doc", b"x" * 100)})
print("DOC:", r.status_code, r.json()["detail"])
print("OK")
