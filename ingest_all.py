from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from blog_ingest import ingest_blog
from build_vector_db import build_vector_db
from catalog_pdf_ingest import ingest_catalog_pdfs
from config import get_settings
from line_ingest import ingest_line_exports


def file_row(step: str, path: Path, status: str, error: Optional[str] = None) -> Dict[str, object]:
    exists = path.exists()
    return {
        "step": step,
        "output_path": str(path),
        "exists": exists,
        "file_size_bytes": path.stat().st_size if exists else 0,
        "status": status,
        "error": error,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }


def run_step(step_name: str, func, report_rows: List[Dict[str, object]]) -> Optional[Path]:
    try:
        output = func()
        report_rows.append(file_row(step_name, Path(output), "ok"))
        return Path(output)
    except Exception as exc:
        report_rows.append(
            {
                "step": step_name,
                "output_path": "",
                "exists": False,
                "file_size_bytes": 0,
                "status": "error",
                "error": str(exc),
                "finished_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all ingestion steps and rebuild the vector DB.")
    parser.add_argument("--blog-max-posts", type=int, default=None, help="Optional Blog post limit for testing.")
    parser.add_argument("--pdf-max-pages", type=int, default=None, help="Optional page limit per PDF for testing.")
    parser.add_argument("--pdf-file-limit", type=int, default=None, help="Optional PDF file limit for testing.")
    parser.add_argument("--skip-vector-db", action="store_true", help="Run ingestion without rebuilding Chroma.")
    args = parser.parse_args()

    settings = get_settings()
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    report_rows: List[Dict[str, object]] = []

    report_path = settings.reports_dir / "ingest_report.csv"
    try:
        run_step("line_ingest", ingest_line_exports, report_rows)
        run_step("blog_ingest", lambda: ingest_blog(max_posts=args.blog_max_posts), report_rows)
        run_step(
            "catalog_pdf_ingest",
            lambda: ingest_catalog_pdfs(max_pages=args.pdf_max_pages, file_limit=args.pdf_file_limit),
            report_rows,
        )

        if not args.skip_vector_db:
            try:
                result = build_vector_db()
                report_rows.append(
                    {
                        "step": "build_vector_db",
                        "output_path": str(result.vector_db_dir),
                        "exists": result.vector_db_dir.exists(),
                        "file_size_bytes": 0,
                        "status": "ok",
                        "error": None,
                        "input_rows": result.input_rows,
                        "deduped_rows": result.deduped_rows,
                        "duplicate_rows": result.duplicate_rows,
                        "source_counts": result.source_counts,
                        "finished_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )
            except Exception as exc:
                report_rows.append(
                    {
                        "step": "build_vector_db",
                        "output_path": str(settings.vector_db_dir),
                        "exists": settings.vector_db_dir.exists(),
                        "file_size_bytes": 0,
                        "status": "error",
                        "error": str(exc),
                        "finished_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )
                raise
    finally:
        pd.DataFrame(report_rows).to_csv(report_path, index=False, encoding="utf-8-sig")
        print(f"Ingest report: {report_path}")


if __name__ == "__main__":
    main()
