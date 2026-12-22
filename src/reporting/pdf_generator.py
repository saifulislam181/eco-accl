import os
import io
import json
import time
import hashlib
import logging
import textwrap
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from config import DEFAULT_OUTPUT_DIR

logger = logging.getLogger("PDF_Generator")


def record_digest(record):
    """SHA-256 over the canonical JSON of the whole measurement record (inputs + results)."""
    blob = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def generate_pdf_report(record, output_path):
    gpu, h, c = record["gpu"], record["health"], record["carbon"]
    digest = record["digest_sha256"]
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    buf = io.BytesIO()
    cv = canvas.Canvas(buf, pagesize=letter)
    y = 750

    def line(txt, font="Helvetica", size=10, dy=15, x=50):
        nonlocal y
        cv.setFont(font, size)
        for part in textwrap.wrap(str(txt), 95) or [""]:
            cv.drawString(x, y, part)
            y -= dy

    line("EcoAccel-ITAD Diagnostic & Carbon Record", "Helvetica-Bold", 16, 20)
    line(f"Issued: {record['issued_utc']}   (self-issued, not third-party verified)", size=9)
    if not h["valid"]:
        line("RESULT: INVALID - NOT A CERTIFICATE", "Helvetica-Bold", 13, 18)
        for r in h["reasons"]:
            line(f"- {r}", x=60)
    line("")
    line("1. Device", "Helvetica-Bold", 12)
    line(f"Name: {gpu['name']}   Index: {gpu['index']}   Driver: {record['environment'].get('driver')}", x=60)
    line("2. Health (measured factors only)", "Helvetica-Bold", 12)
    line(f"S_accel: {h['s_accel']}   Status: {h['status']}   Coverage: {h['coverage']}", x=60)
    for k, v in h["factors"].items():
        line(f"{k}: {'n/a (not measurable)' if v is None else v}", x=70)
    line(f"Median GEMM TFLOPS: {h['median_tflops']} (trials {h['tflops_trials']}, ref {h['ref_tflops']})", x=60)
    line(f"Max temp: {h['max_temperature_c']} C   Avg power: {h['avg_power_watts']} W", x=60)
    for n in h.get("notes", []):
        line(f"Note: {n}", size=8, dy=11, x=60)
    line("3. Scope 3 embodied carbon", "Helvetica-Bold", 12)
    line(f"C_saved: {c['c_saved_kg_co2e']} kg CO2e   R_life: {c['r_life']}   Extension: {c['lifecycle_extension_years']} y", x=60)
    line(f"{c['note']}", size=8, dy=11, x=60)
    line(f"C_embodied={c['embodied_base_kg']} kg (representative baseline, not a published figure), gamma={c['gamma']}", size=8, dy=11, x=60)
    line("")
    line("Record digest (SHA-256 of the full JSON record saved next to this file):", "Helvetica-Bold", 9)
    line(digest, "Courier", 8)
    cv.save()
    with open(output_path, "wb") as f:
        f.write(buf.getvalue())
    return output_path
