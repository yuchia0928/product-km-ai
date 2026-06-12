from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import chromadb
import pandas as pd
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from config import get_settings


CHUNK_FILES = [
    "line_chunks.jsonl",
    "blog_chunks.jsonl",
    "catalog_chunks.jsonl",
]

PRODUCT_COLLECTION_NAME = "product_km_chunks"

METADATA_FIELDS = [
    "source_type",
    "source_title",
    "source_url",
    "source_file",
    "source_page",
    "source_date",
    "product_category",
    "product_name",
    "model_no",
    "reviewed",
]


@dataclass
class VectorBuildResult:
    input_rows: int
    deduped_rows: int
    duplicate_rows: int
    source_counts: Dict[str, int]
    collection_name: str
    vector_db_dir: Path


def stable_id(*parts: object) -> str:
    raw = "|".join("" if part is None else str(part) for part in parts).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def normalize_content(text: object) -> str:
    return " ".join(str(text or "").split())


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path} line {line_no}: {exc}") from exc
            if row.get("content"):
                rows.append(row)
    return rows


def load_chunks(processed_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for file_name in CHUNK_FILES:
        rows.extend(read_jsonl(processed_dir / file_name))

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["content"] = df["content"].astype(str)
    df["content_key"] = df["content"].map(normalize_content).map(
        lambda content: stable_id("content", content)
    )
    df["id"] = df.apply(
        lambda row: str(row.get("id") or stable_id(row.get("source_type"), row.get("content_key"))),
        axis=1,
    )
    return df


def dedupe_chunks(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df[df["content"].map(lambda value: bool(normalize_content(value)))].copy()
    df = df.drop_duplicates(subset=["content_key"], keep="first").copy()
    df = df.drop_duplicates(subset=["id"], keep="first").copy()
    return df


def metadata_from_row(row: pd.Series) -> Dict[str, str]:
    metadata: Dict[str, str] = {}
    for field in METADATA_FIELDS:
        value = row.get(field)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            metadata[field] = ""
        else:
            metadata[field] = str(value)

    # Extra fields used by the UI and source display.
    for field in [
        "question",
        "answer",
        "questioner",
        "answerer",
        "source_excerpt",
        "tags",
        "published_date",
        "updated_date",
        "possible_scanned_page",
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
    ]:
        if field in row.index:
            value = row.get(field)
            metadata[field] = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    return metadata


def batch_iterable(items: List[object], batch_size: int) -> Iterable[List[object]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def reset_collection(client: chromadb.PersistentClient, collection_name: str, embedding_function: OpenAIEmbeddingFunction):
    existing_names = [collection.name for collection in client.list_collections()]
    if collection_name in existing_names:
        client.delete_collection(collection_name)
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )


def reset_vector_db_directory(vector_db_dir: Path) -> None:
    if vector_db_dir.exists():
        shutil.rmtree(vector_db_dir)


def replace_vector_db_directory(staging_dir: Path, target_dir: Path) -> None:
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.move(str(staging_dir), str(target_dir))


def stop_chroma_client(client: chromadb.PersistentClient) -> None:
    if hasattr(client, "clear_system_cache"):
        client.clear_system_cache()


def validate_embedding_access(embedding_function: OpenAIEmbeddingFunction) -> None:
    try:
        embedding_function(["embedding access check"])
    except Exception as exc:
        message = str(exc)
        if "invalid_api_key" in message or "Incorrect API key" in message or "401" in message:
            raise RuntimeError(
                "OpenAI embeddings failed because OPENAI_API_KEY is invalid. "
                "Update .env with a valid key, then rerun: python build_vector_db.py"
            ) from exc
        if "insufficient_quota" in message or "RateLimitError" in message or "429" in message:
            raise RuntimeError(
                "OpenAI embeddings failed because the API key has insufficient quota. "
                "Check billing/quota, then rerun: python build_vector_db.py"
            ) from exc
        raise RuntimeError(f"OpenAI embeddings preflight failed: {exc}") from exc


def build_vector_db(batch_size: int = 100) -> VectorBuildResult:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Copy .env.example to .env and set the key.")

    df = load_chunks(settings.processed_dir)
    input_rows = len(df)
    if df.empty:
        raise RuntimeError("No chunks found. Run ingest_all.py or individual ingest scripts first.")

    deduped = dedupe_chunks(df)
    duplicate_rows = input_rows - len(deduped)
    source_counts = deduped["source_type"].fillna("unknown").astype(str).value_counts().to_dict()

    embedding_function = OpenAIEmbeddingFunction(
        api_key=settings.openai_api_key,
        model_name=settings.openai_embedding_model,
    )

    target_dir = Path("vector_db")
    reset_vector_db_directory(target_dir)

    client = chromadb.PersistentClient(path=str(target_dir))
    collection = client.get_or_create_collection(
        name=PRODUCT_COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )

    ids = deduped["id"].astype(str).tolist()
    documents = deduped["content"].astype(str).tolist()
    metadatas = [metadata_from_row(row) for _, row in deduped.iterrows()]

    for id_batch, doc_batch, metadata_batch in zip(
        batch_iterable(ids, batch_size),
        batch_iterable(documents, batch_size),
        batch_iterable(metadatas, batch_size),
    ):
        try:
            collection.add(ids=id_batch, documents=doc_batch, metadatas=metadata_batch)
        except Exception as exc:
            message = str(exc)
            if "invalid_api_key" in message or "Incorrect API key" in message or "401" in message:
                raise RuntimeError(
                    "OpenAI embeddings failed because OPENAI_API_KEY is invalid. "
                    "Update .env with a valid key, then rerun: python build_vector_db.py"
                ) from exc
            if "insufficient_quota" in message or "RateLimitError" in message or "429" in message:
                raise RuntimeError(
                    "OpenAI embeddings failed because the API key has insufficient quota. "
                    "Check billing/quota, then rerun: python build_vector_db.py"
                ) from exc
            raise RuntimeError(f"Failed to add embeddings to Chroma: {exc}") from exc

    immediate_count = collection.count()
    if immediate_count != len(deduped):
        raise RuntimeError(f"Chroma immediate count mismatch: expected {len(deduped)}, got {immediate_count}")

    stop_chroma_client(client)

    verify_client = chromadb.PersistentClient(path=str(target_dir))
    verify_collection = verify_client.get_collection(name=PRODUCT_COLLECTION_NAME, embedding_function=embedding_function)
    persisted_count = verify_collection.count()
    stop_chroma_client(verify_client)
    if persisted_count != len(deduped):
        raise RuntimeError(f"Chroma persisted count mismatch: expected {len(deduped)}, got {persisted_count}")

    print(f"Vector DB rebuilt: {persisted_count} chunks")
    print(f"Duplicates removed: {duplicate_rows}")
    print(f"Source counts: {source_counts}")

    return VectorBuildResult(
        input_rows=input_rows,
        deduped_rows=len(deduped),
        duplicate_rows=duplicate_rows,
        source_counts=source_counts,
        collection_name=PRODUCT_COLLECTION_NAME,
        vector_db_dir=target_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Chroma vector DB from processed knowledge chunks.")
    parser.add_argument("--batch-size", type=int, default=100, help="Embedding upsert batch size.")
    args = parser.parse_args()
    build_vector_db(batch_size=args.batch_size)


if __name__ == "__main__":
    main()
