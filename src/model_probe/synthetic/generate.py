"""Generate a small synthetic calibration set: invoices with dense line-item tables, ID-card-like
pages with small print, and long text memos. All names, numbers and ids are made up."""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

VENDORS = ["Kestrel Supplies", "Blue Lotus Traders", "Northwind Paper Co", "Saffron Office Mart", "Orbit Hardware"]
ITEMS = ["A4 paper ream", "Toner cartridge", "Stapler", "Desk lamp", "USB-C cable", "Notebook pack",
         "Whiteboard marker", "Ergonomic chair", "Monitor stand", "Label printer", "Shipping boxes", "Tape roll"]
NAMES = ["ARJUN MEHTA", "PRIYA NAIR", "ROHAN DAS", "ANANYA IYER", "VIKRAM RAO", "MEERA SHAH"]

# The invoice schema keeps a common mistake on purpose (total before line_items) so that
# `lint` and `diagnose` have something to find.
SCHEMAS = {
    "invoice": {"type": "object", "properties": {
        "invoice_number": {"type": "string"},
        "invoice_date": {"type": "string", "format": "date"},
        "vendor": {"type": "string"},
        "total": {"type": "number"},
        "line_items": {"type": "array", "items": {"type": "object", "properties": {
            "description": {"type": "string"}, "amount": {"type": "number"}},
            "required": ["description", "amount"], "additionalProperties": False}},
    }, "required": ["invoice_number", "invoice_date", "vendor", "total", "line_items"], "additionalProperties": False},
    "id_card": {"type": "object", "properties": {
        "document_number": {"type": "string"},
        "holder_name": {"type": "string"},
        "date_of_birth": {"type": "string", "format": "date"},
        "expiry": {"type": "string", "format": "date"},
    }, "required": ["document_number", "holder_name", "date_of_birth", "expiry"], "additionalProperties": False},
    "memo": {"type": "object", "properties": {
        "contract_id": {"type": "string"},
        "renewal_date": {"type": "string", "format": "date"},
        "notice_days": {"type": "integer"},
        "days_until_renewal": {"type": "integer", "description": "days from 2026-12-01 to renewal_date"},
    }, "required": ["contract_id", "renewal_date", "notice_days", "days_until_renewal"], "additionalProperties": False},
}


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], s: str, size: int) -> list[float]:
    f = _font(size)
    x0, y0, x1, y1 = draw.textbbox(xy, s, font=f)
    draw.text(xy, s, fill="black", font=f)
    return [float(x0), float(y0), float(x1), float(y1)]


def invoice(rng: random.Random, i: int, out: Path) -> dict:
    rows = rng.choice([4, 6, 18, 24])
    small = 13 if rows >= 15 else 16
    W, H = 1240, 1754  # A4 at 150 dpi
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    bb: dict[str, list[float]] = {}
    px: dict[str, float] = {}
    gold: dict = {}
    gold["vendor"] = rng.choice(VENDORS)
    bb["vendor"] = _text(d, (80, 70), gold["vendor"], 40)
    gold["invoice_number"] = f"INV-{rng.randint(10000, 99999)}"
    _text(d, (80, 150), "Invoice no:", 20)
    bb["invoice_number"] = _text(d, (230, 150), gold["invoice_number"], 20)
    gold["invoice_date"] = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    _text(d, (80, 185), "Date:", 20)
    bb["invoice_date"] = _text(d, (230, 185), gold["invoice_date"], 20)
    y = 260
    _text(d, (80, y), "Description", small + 2)
    _text(d, (1000, y), "Amount", small + 2)
    gold["line_items"] = []
    for r in range(rows):
        y += small + 12
        desc, amt = rng.choice(ITEMS), round(rng.uniform(80, 4800), 2)
        gold["line_items"].append({"description": desc, "amount": amt})
        bb[f"line_items.{r}.description"] = _text(d, (80, y), desc, small)
        bb[f"line_items.{r}.amount"] = _text(d, (1000, y), f"{amt:,.2f}", small)
        px[f"line_items.{r}.description"] = px[f"line_items.{r}.amount"] = small * 0.72
    gold["total"] = round(sum(x["amount"] for x in gold["line_items"]), 2)
    y += 60
    _text(d, (800, y), "Total:", 24)
    bb["total"] = _text(d, (1000, y), f"{gold['total']:,.2f}", 24)
    px.update(vendor=40 * 0.72, invoice_number=20 * 0.72, invoice_date=20 * 0.72, total=24 * 0.72)
    name = f"images/inv_{i:03d}.png"
    img.save(out / name)
    return {"id": f"inv_{i:03d}", "image": name, "schema": "schemas/invoice.json", "gold": gold, "bboxes": bb, "meta": {"rows": rows, "text_px": px}}


def id_card(rng: random.Random, i: int, out: Path) -> dict:
    W, H = 1600, 1000
    img = Image.new("RGB", (W, H), (235, 240, 245))
    d = ImageDraw.Draw(img)
    gold = {"document_number": f"Z{rng.randint(1000000, 9999999)}", "holder_name": rng.choice(NAMES),
            "date_of_birth": f"19{rng.randint(70, 99)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            "expiry": f"20{rng.randint(28, 36)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"}
    bb, px = {}, {}
    _text(d, (60, 50), "SAMPLE IDENTITY CARD (synthetic)", 34)
    for n, (k, label, size) in enumerate([("document_number", "Document No.", 15), ("holder_name", "Name", 26),
                                          ("date_of_birth", "Date of birth", 14), ("expiry", "Date of expiry", 14)]):
        y = 200 + n * 110
        _text(d, (500, y), label, 13)
        bb[k] = _text(d, (500, y + 26), gold[k], size)
        px[k] = size * 0.72
    name = f"images/id_{i:03d}.png"
    img.save(out / name)
    return {"id": f"id_{i:03d}", "image": name, "schema": "schemas/id_card.json", "gold": gold, "bboxes": bb, "meta": {"text_px": px}}


def memo(rng: random.Random, i: int) -> dict:
    filler = ("The parties met to review the quarterly service levels, escalation paths and the reporting "
              "cadence agreed in the master agreement. ")
    cid = f"CT-{rng.randint(1000, 9999)}"
    renewal = f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    notice = rng.choice([30, 45, 60, 90])
    long = i % 2 == 0
    n = 120 if long else 8
    where = (0.5 if i % 4 == 0 else 0.1) if long else 0.5
    ev_renewal = f"The contract renews on {renewal}."
    paras = [filler] * n
    paras.insert(int(n * where), ev_renewal + " ")
    paras.insert(0, f"Contract {cid}. Either party may exit with {notice} days notice. ")
    gold = {"contract_id": cid, "renewal_date": renewal, "notice_days": notice,
            "days_until_renewal": 30 + rng.randint(0, 300)}
    return {"id": f"memo_{i:03d}", "text": "".join(paras), "schema": "schemas/memo.json", "gold": gold,
            "evidence": {"contract_id": f"Contract {cid}.", "renewal_date": ev_renewal,
                         "notice_days": f"{notice} days notice"},
            "meta": {"computed": ["days_until_renewal"]}}


def write_demo(out: str | Path, n_invoices: int = 8, n_ids: int = 6, n_memos: int = 6, seed: int = 7) -> Path:
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    items = [invoice(rng, i, out) for i in range(n_invoices)]
    items += [id_card(rng, i, out) for i in range(n_ids)]
    items += [memo(rng, i) for i in range(n_memos)]
    (out / "items.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n")
    (out / "schemas").mkdir(exist_ok=True)
    for k, v in SCHEMAS.items():
        (out / "schemas" / f"{k}.json").write_text(json.dumps(v, indent=2) + "\n")
    return out
