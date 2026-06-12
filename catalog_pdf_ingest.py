from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from config import get_settings


MODEL_RE = re.compile(
    r"\b(?:LED|OD|OA|AR|MR|RP|DLM|T5|T8|E27|E14|GU10|BR|PAR|PL|GA)[-_A-Z0-9]{2,}(?:[-_][A-Z0-9]{1,})*\b",
    re.IGNORECASE,
)

PRODUCT_COLUMNS = [
    "id",
    "source_type",
    "source_file",
    "source_page",
    "product_category",
    "product_name",
    "model_no",
    "wattage",
    "voltage",
    "color_temperature",
    "lumen",
    "cri",
    "beam_angle",
    "size",
    "material",
    "ip_rating",
    "certification",
    "possible_scanned_page",
    "source_excerpt",
]


class CatalogSpecs(BaseModel):
    model_no: Optional[str] = None
    wattage: Optional[str] = None
    voltage: Optional[str] = None
    color_temperature: Optional[str] = None
    lumen: Optional[str] = None
    cri: Optional[str] = None
    beam_angle: Optional[str] = None
    size: Optional[str] = None
    material: Optional[str] = None
    ip_rating: Optional[str] = None
    certification: Optional[str] = None


def stable_id(*parts: object) -> str:
    raw = "|".join("" if part is None else str(part) for part in parts).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def normalize_space(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def require_pdf_dependencies() -> tuple[object, object]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required. Install with: pip install PyMuPDF") from exc

    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError("pdfplumber is required. Install with: pip install pdfplumber") from exc

    return fitz, pdfplumber


def split_text_into_chunks(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = normalize_space(text)
    if not text:
        return []

    paragraphs = [part.strip() for part in re.split(r"\n{2,}", text) if part.strip()]
    chunks: List[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 <= chunk_size:
            current = f"{current}\n\n{paragraph}".strip()
            continue
        if current:
            chunks.append(current)
        if len(paragraph) <= chunk_size:
            current = paragraph
        else:
            step = max(1, chunk_size - overlap)
            for start in range(0, len(paragraph), step):
                chunk = paragraph[start : start + chunk_size].strip()
                if chunk:
                    chunks.append(chunk)
            current = ""

    if current:
        chunks.append(current)

    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    result = [chunks[0]]
    for idx in range(1, len(chunks)):
        prefix = chunks[idx - 1][-overlap:].strip()
        result.append(f"{prefix}\n{chunks[idx]}".strip())
    return result


def extract_first(pattern: str, text: str, flags: int = re.IGNORECASE) -> Optional[str]:
    match = re.search(pattern, text, flags)
    if not match:
        return None
    if match.groups():
        return normalize_space(match.group(1))
    return normalize_space(match.group(0))


def extract_all_unique(pattern: str, text: str, flags: int = re.IGNORECASE) -> Optional[str]:
    values = []
    for match in re.findall(pattern, text, flags):
        if isinstance(match, tuple):
            value = next((item for item in match if item), "")
        else:
            value = match
        value = normalize_space(str(value))
        if value:
            values.append(value)
    unique = list(dict.fromkeys(values))
    return ", ".join(unique) if unique else None


def extract_model_numbers(text: str) -> Optional[str]:
    ignored = {"LED", "PDF", "HTML", "HTTP", "HTTPS"}
    models = []
    for match in MODEL_RE.findall(text or ""):
        model = match.upper().strip("_-")
        if model in ignored or len(model) < 4:
            continue
        models.append(model)
    unique = list(dict.fromkeys(models))
    return ", ".join(unique) if unique else None


def extract_specs(text: str) -> CatalogSpecs:
    compact = normalize_space(text)
    return CatalogSpecs(
        model_no=extract_model_numbers(compact),
        wattage=extract_all_unique(r"\b\d+(?:\.\d+)?\s?W\b", compact),
        voltage=extract_all_unique(r"\b(?:AC|DC)?\s?\d{2,3}(?:-\d{2,3})?\s?V\b", compact),
        color_temperature=extract_all_unique(r"\b\d{4}\s?K\b|(?:黃光|自然光|白光|晝光色|暖白)", compact),
        lumen=extract_all_unique(r"\b\d{2,6}\s?(?:lm|LM|流明)\b", compact),
        cri=extract_first(r"(?:CRI|Ra|演色性)\s*[:：]?\s*(?:>|≥)?\s?(\d{2,3})", compact),
        beam_angle=extract_all_unique(r"\b\d{1,3}\s?(?:°|度)\b", compact),
        size=extract_first(
            r"(?:尺寸|規格|開孔|孔徑|直徑|長|寬|高)\s*[:：]?\s*([0-9.,\s×xX*ØΦφ\-]+(?:mm|cm|公分|毫米)?)",
            compact,
        ),
        material=extract_first(r"(?:材質)\s*[:：]?\s*([\u4e00-\u9fffA-Za-z0-9／/、+\-\s]{2,40})", compact),
        ip_rating=extract_all_unique(r"\bIP\s?\d{2}\b", compact),
        certification=extract_all_unique(r"\b(?:BSMI|CNS|CE|RoHS|UL|ETL|FCC|NCC|PSE|節能標章|防火標章)\b", compact),
    )


def infer_product_category(pdf_name: str, text: str) -> Optional[str]:
    joined = f"{pdf_name}\n{text[:800]}"
    categories = [
        "水晶燈",
        "半吸頂燈",
        "吸頂燈",
        "小吸頂燈",
        "吊燈",
        "餐吊燈",
        "日光燈",
        "童趣燈",
        "壁燈",
        "吊扇",
        "軌道燈",
        "崁燈",
        "投光燈",
        "泛光燈",
        "草皮燈",
        "戶外燈",
        "燈泡",
        "燈管",
    ]
    for category in categories:
        if category in joined:
            return category
    return None


def infer_product_name(text: str, model_no: Optional[str]) -> Optional[str]:
    lines = [normalize_space(line) for line in text.splitlines() if normalize_space(line)]
    for line in lines[:12]:
        if model_no and any(model in line.upper() for model in model_no.split(", ")):
            continue
        if len(line) <= 50 and re.search(r"[\u4e00-\u9fff]", line):
            return line
    return None


def table_to_text(table: Sequence[Sequence[object]]) -> str:
    rows = []
    for row in table:
        cells = [normalize_space(str(cell or "")) for cell in row]
        cells = [cell for cell in cells if cell]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def extract_pdfplumber_page(pdf: object, page_index: int) -> tuple[str, int]:
    try:
        page = pdf.pages[page_index]
        page_text = page.extract_text(x_tolerance=1, y_tolerance=3) or ""
        tables = page.extract_tables() or []
        table_texts = [table_to_text(table) for table in tables if table]
        full_text = "\n\n".join(part for part in [page_text, *table_texts] if part.strip())
        return normalize_space(full_text), len(tables)
    except Exception:
        return "", 0


def build_chunk_content(
    pdf_path: Path,
    page_no: int,
    product_category: Optional[str],
    specs: CatalogSpecs,
    possible_scanned_page: bool,
    chunk_text: str,
) -> str:
    parts = [
        "來源：產品目錄 PDF",
        f"檔名：{pdf_path.name}",
        f"頁碼：{page_no}",
        f"產品分類：{product_category}" if product_category else None,
        f"型號：{specs.model_no}" if specs.model_no else None,
        f"瓦數：{specs.wattage}" if specs.wattage else None,
        f"電壓：{specs.voltage}" if specs.voltage else None,
        f"色溫：{specs.color_temperature}" if specs.color_temperature else None,
        f"流明：{specs.lumen}" if specs.lumen else None,
        f"CRI：{specs.cri}" if specs.cri else None,
        f"角度：{specs.beam_angle}" if specs.beam_angle else None,
        f"尺寸：{specs.size}" if specs.size else None,
        f"材質：{specs.material}" if specs.material else None,
        f"IP 等級：{specs.ip_rating}" if specs.ip_rating else None,
        f"認證：{specs.certification}" if specs.certification else None,
        "可能是掃描頁：是" if possible_scanned_page else None,
        chunk_text,
    ]
    return "\n".join(part for part in parts if part)


def product_rows_from_page(
    pdf_path: Path,
    page_no: int,
    product_category: Optional[str],
    product_name: Optional[str],
    specs: CatalogSpecs,
    possible_scanned_page: bool,
    page_text: str,
) -> List[Dict[str, object]]:
    models = [item.strip() for item in (specs.model_no or "").split(",") if item.strip()]
    if not models:
        models = [None]

    rows = []
    for model in models:
        rows.append(
            {
                "id": stable_id("catalog_product", pdf_path.name, page_no, model or "page"),
                "source_type": "catalog_pdf",
                "source_file": pdf_path.name,
                "source_page": page_no,
                "product_category": product_category,
                "product_name": product_name,
                "model_no": model,
                "wattage": specs.wattage,
                "voltage": specs.voltage,
                "color_temperature": specs.color_temperature,
                "lumen": specs.lumen,
                "cri": specs.cri,
                "beam_angle": specs.beam_angle,
                "size": specs.size,
                "material": specs.material,
                "ip_rating": specs.ip_rating,
                "certification": specs.certification,
                "possible_scanned_page": possible_scanned_page,
                "source_excerpt": page_text[:1000] if page_text else None,
            }
        )
    return rows


def parse_pdf(pdf_path: Path, max_pages: Optional[int] = None) -> tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    fitz, pdfplumber = require_pdf_dependencies()
    settings = get_settings()
    chunks: List[Dict[str, object]] = []
    product_rows: List[Dict[str, object]] = []
    scanned_pages = 0
    table_pages = 0
    error: Optional[str] = None

    plumber_doc = None
    try:
        doc = fitz.open(str(pdf_path))
        plumber_doc = pdfplumber.open(str(pdf_path))
    except Exception as exc:
        if "doc" in locals():
            doc.close()
        return [], [], {
            "source_file": pdf_path.name,
            "page_count": 0,
            "chunk_count": 0,
            "product_row_count": 0,
            "possible_scanned_pages": 0,
            "table_pages": 0,
            "status": "error",
            "error": str(exc),
            "ingested_at": now_iso(),
        }

    page_count = len(doc)
    pages_to_process = min(page_count, max_pages) if max_pages else page_count

    for page_index in tqdm(range(pages_to_process), desc=pdf_path.name, leave=False):
        page_no = page_index + 1
        try:
            page = doc.load_page(page_index)
            pymupdf_text = normalize_space(page.get_text("text") or "")
            plumber_text, table_count = extract_pdfplumber_page(plumber_doc, page_index)
            table_pages += 1 if table_count else 0

            page_text = pymupdf_text
            if len(plumber_text) > len(page_text):
                page_text = plumber_text
            elif plumber_text and plumber_text not in page_text:
                page_text = normalize_space(f"{page_text}\n\n{plumber_text}")

            possible_scanned_page = len(page_text) < 80
            if possible_scanned_page:
                scanned_pages += 1

            specs = extract_specs(page_text)
            product_category = infer_product_category(pdf_path.stem, page_text)
            product_name = infer_product_name(page_text, specs.model_no)

            page_chunks = split_text_into_chunks(page_text, settings.chunk_size, settings.chunk_overlap)
            if not page_chunks:
                page_chunks = ["本頁文字抽取不足，可能是掃描頁或圖片型 PDF。"]

            for chunk_index, chunk_text in enumerate(page_chunks, start=1):
                chunks.append(
                    {
                        "id": stable_id("catalog_pdf", pdf_path.name, page_no, chunk_index, chunk_text[:80]),
                        "source_type": "catalog_pdf",
                        "source_title": pdf_path.stem,
                        "source_file": pdf_path.name,
                        "source_page": page_no,
                        "source_date": None,
                        "product_category": product_category,
                        "product_name": product_name,
                        "model_no": specs.model_no,
                        "wattage": specs.wattage,
                        "voltage": specs.voltage,
                        "color_temperature": specs.color_temperature,
                        "lumen": specs.lumen,
                        "cri": specs.cri,
                        "beam_angle": specs.beam_angle,
                        "size": specs.size,
                        "material": specs.material,
                        "ip_rating": specs.ip_rating,
                        "certification": specs.certification,
                        "possible_scanned_page": possible_scanned_page,
                        "chunk_index": chunk_index,
                        "content": build_chunk_content(
                            pdf_path,
                            page_no,
                            product_category,
                            specs,
                            possible_scanned_page,
                            chunk_text,
                        ),
                    }
                )

            product_rows.extend(
                product_rows_from_page(
                    pdf_path,
                    page_no,
                    product_category,
                    product_name,
                    specs,
                    possible_scanned_page,
                    page_text,
                )
            )
        except Exception as exc:
            error = str(exc)
            chunks.append(
                {
                    "id": stable_id("catalog_pdf_error", pdf_path.name, page_no, error),
                    "source_type": "catalog_pdf",
                    "source_title": pdf_path.stem,
                    "source_file": pdf_path.name,
                    "source_page": page_no,
                    "source_date": None,
                    "product_category": None,
                    "product_name": None,
                    "model_no": None,
                    "possible_scanned_page": True,
                    "chunk_index": 1,
                    "content": f"來源：產品目錄 PDF\n檔名：{pdf_path.name}\n頁碼：{page_no}\n本頁解析失敗：{error}",
                }
            )

    if plumber_doc is not None:
        plumber_doc.close()
    doc.close()
    report = {
        "source_file": pdf_path.name,
        "page_count": page_count,
        "processed_pages": pages_to_process,
        "chunk_count": len(chunks),
        "product_row_count": len(product_rows),
        "possible_scanned_pages": scanned_pages,
        "table_pages": table_pages,
        "status": "ok" if error is None else "partial_error",
        "error": error,
        "ingested_at": now_iso(),
    }
    return chunks, product_rows, report


def write_jsonl(rows: Iterable[Dict[str, object]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def ingest_catalog_pdfs(max_pages: Optional[int] = None, file_limit: Optional[int] = None) -> Path:
    settings = get_settings()
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    pdf_paths = sorted(path for path in settings.catalog_pdfs_dir.glob("*.pdf") if path.is_file())
    if file_limit:
        pdf_paths = pdf_paths[:file_limit]

    all_chunks: List[Dict[str, object]] = []
    all_products: List[Dict[str, object]] = []
    report_rows: List[Dict[str, object]] = []
    seen_chunk_ids: set[str] = set()
    seen_product_ids: set[str] = set()

    for pdf_path in tqdm(pdf_paths, desc="Catalog PDFs"):
        chunks, products, report = parse_pdf(pdf_path, max_pages=max_pages)
        for chunk in chunks:
            chunk_id = str(chunk["id"])
            if chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk_id)
                all_chunks.append(chunk)
        for product in products:
            product_id = str(product["id"])
            if product_id not in seen_product_ids:
                seen_product_ids.add(product_id)
                all_products.append(product)
        report_rows.append(report)

    chunks_path = settings.processed_dir / "catalog_chunks.jsonl"
    products_path = settings.processed_dir / "catalog_products.csv"
    report_path = settings.reports_dir / "catalog_ingest_report.csv"

    write_jsonl(all_chunks, chunks_path)
    pd.DataFrame(all_products, columns=PRODUCT_COLUMNS).to_csv(products_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(report_rows).to_csv(report_path, index=False, encoding="utf-8-sig")

    print(f"Catalog chunks: {chunks_path} ({len(all_chunks)} rows)")
    print(f"Catalog products: {products_path} ({len(all_products)} rows)")
    print(f"Catalog ingest report: {report_path} ({len(report_rows)} rows)")
    return chunks_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest catalog PDFs into RAG chunks and product spec rows.")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional page limit per PDF for testing.")
    parser.add_argument("--file-limit", type=int, default=None, help="Optional PDF file limit for testing.")
    args = parser.parse_args()
    ingest_catalog_pdfs(max_pages=args.max_pages, file_limit=args.file_limit)


if __name__ == "__main__":
    main()
