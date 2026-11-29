"""Opt-in PDF smoke tests against a running local OXR model stack."""

import json
import os
from pathlib import Path
import time

import httpx
from PIL import Image, ImageDraw, ImageFont
import pytest


pytestmark = pytest.mark.skipif(not os.getenv("OXR_TEST_URL"), reason="requires a running OXR stack")


@pytest.fixture
def artifacts(tmp_path):
    path = Path(os.getenv("OXR_PDF_OUTPUT_DIR", str(tmp_path)))
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_pdf(path):
    start = time.perf_counter()
    with httpx.Client(timeout=900, trust_env=False) as client, path.open("rb") as handle:
        response = client.post(
            os.environ["OXR_TEST_URL"].rstrip("/") + "/v1/parse/sync",
            files={"file": (path.name, handle, "application/pdf")},
            data={"api_key": "dummy", "output_formats": ["markdown", "json"]},
        )
    path.with_suffix(".response.json").write_text(response.text, encoding="utf-8")
    response.raise_for_status()
    payload = response.json()
    assert payload["code"] == 0, payload
    result = payload["data"]["result"]
    path.with_suffix(".md").write_text(result["outputs"]["markdown"], encoding="utf-8")
    path.with_suffix(".timing.json").write_text(json.dumps({"seconds": time.perf_counter() - start}))
    return result["outputs"]


def test_native_invoice(artifacts):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    path = artifacts / "native-invoice.pdf"
    doc = canvas.Canvas(str(path), pagesize=(612, 792))
    doc.setFont("Helvetica-Bold", 20)
    doc.drawString(50, 730, "APPLE SILICON TEST INVOICE")
    doc.setFont("Helvetica", 12)
    for y, text in [(690, "Invoice: INV-2026-001"), (670, "Customer: Example Company"),
                    (650, "Date: November 30, 2026")]:
        doc.drawString(50, y, text)
    rows = [("Item", "Quantity", "Amount"), ("Document parsing", "3", "$90.00"),
            ("Quality review", "1", "$33.45"), ("Total", "", "$123.45")]
    for index, row in enumerate(rows):
        y = 600 - index * 35
        for x, text in zip([60, 340, 450], row):
            doc.drawString(x, y, text)
        doc.line(50, y - 10, 560, y - 10)
    for x in [50, 325, 435, 560]:
        doc.line(x, 615, x, 485)
    doc.drawString(50, 430, "Payment is due within 30 days. Thank you.")
    doc.save()

    output = parse_pdf(path)
    assert len(output["json"]["pages"]) == 1
    for text in ["APPLE SILICON TEST INVOICE", "INV-2026-001", "Example Company",
                 "Payment is due within 30 days."]:
        assert text in output["markdown"]
    tables = [block for block in output["json"]["pages"][0]["blocks"] if block["type"] == "Table"]
    assert len(tables) == 1
    for row in rows:
        for cell in row:
            assert f"<td>{cell}</td>" in tables[0]["content"]


def test_scanned_two_page_report(artifacts):
    path = artifacts / "scanned-report.pdf"
    pages = []
    for number, marker, sentence in [
        (1, "ALPHA-742", "The first page describes the project scope."),
        (2, "BETA-913", "The second page records the final decision."),
    ]:
        image = Image.new("RGB", (1240, 1754), "white")
        draw = ImageDraw.Draw(image)
        draw.text((90, 100), "SCANNED PROJECT REPORT", font=ImageFont.load_default(size=44), fill="black")
        for y, text in [(220, f"Page {number} of 2"), (290, f"Reference code: {marker}"),
                        (360, sentence), (430, "Apple Silicon document recognition validation.")]:
            draw.text((90, y), text, font=ImageFont.load_default(size=32), fill="black")
        pages.append(image)
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=150)

    output = parse_pdf(path)
    assert [page["page_num"] for page in output["json"]["pages"]] == [0, 1]
    for page, marker in zip(output["json"]["pages"], ["ALPHA-742", "BETA-913"]):
        assert marker in " ".join(block.get("content", "") for block in page["blocks"])
    assert output["markdown"].index("ALPHA-742") < output["markdown"].index("BETA-913")
    assert "The first page describes the project scope." in output["markdown"]
    assert "The second page records the final decision." in output["markdown"]
