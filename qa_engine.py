from __future__ import annotations

import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from openai import OpenAI

from config import get_settings


NO_ANSWER = "目前知識庫沒有足夠資料，請洽 PM"
CONFLICT_ANSWER = "資料來源不一致，需 PM 確認"

SPEC_KEYWORDS = ["規格", "尺寸", "瓦數", "幾瓦", "色溫", "流明", "亮度", "電壓", "材質", "CRI", "IP", "認證"]
SCENARIO_KEYWORDS = ["安裝", "施工", "異常", "客訴", "故障", "閃爍", "不亮", "情境", "原因", "怎麼", "如何"]
LINE_KEYWORDS = ["PM", "怎麼回答", "之前", "過去", "LINE", "客人問", "回覆"]
RESTRICTED_KEYWORDS = ["價格", "報價", "庫存", "交期", "認證", "證書"]
PRODUCT_COLLECTION_NAME = "product_km_chunks"


@dataclass
class SourceMatch:
    id: str
    content: str
    metadata: Dict[str, Any]
    distance: float
    priority: int


def load_prompt(path: Path, fallback: str) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return fallback


def question_type(question: str) -> str:
    upper_question = question.upper()
    if any(keyword.upper() in upper_question for keyword in LINE_KEYWORDS):
        return "line_history"
    if any(keyword.upper() in upper_question for keyword in SPEC_KEYWORDS):
        return "spec"
    if any(keyword in question for keyword in SCENARIO_KEYWORDS):
        return "scenario"
    return "general"


def is_reviewed(metadata: Dict[str, Any]) -> bool:
    return str(metadata.get("reviewed", "")).strip().lower() == "true"


def source_priority(metadata: Dict[str, Any], qtype: str) -> int:
    source_type = metadata.get("source_type", "")
    reviewed = is_reviewed(metadata)

    if qtype == "spec":
        if source_type == "catalog_pdf":
            return 0
        if source_type == "blog":
            return 2
        if source_type == "line" and reviewed:
            return 3
        return 5

    if qtype == "scenario":
        if source_type == "blog":
            return 0
        if source_type == "line" and reviewed:
            return 1
        if source_type == "catalog_pdf":
            return 3
        return 5

    if qtype == "line_history":
        if source_type == "line" and reviewed:
            return 0
        if source_type == "line":
            return 1
        if source_type == "blog":
            return 3
        if source_type == "catalog_pdf":
            return 4
        return 5

    if source_type == "line" and reviewed:
        return 0
    if source_type == "catalog_pdf":
        return 1
    if source_type == "blog":
        return 2
    if source_type == "line":
        return 3
    return 5


def format_source_label(metadata: Dict[str, Any]) -> str:
    source_type = metadata.get("source_type", "")
    if source_type == "catalog_pdf":
        page = metadata.get("source_page") or ""
        return f"PDF | {metadata.get('source_file') or metadata.get('source_title') or '產品目錄'} | 頁碼 {page}"
    if source_type == "blog":
        return f"Blog | {metadata.get('source_title') or 'KM Blog'} | {metadata.get('source_url') or ''}"
    if source_type == "line":
        return f"LINE | {metadata.get('source_date') or ''} | {metadata.get('source_title') or metadata.get('source_file') or ''}"
    return f"{source_type or '來源'} | {metadata.get('source_title') or metadata.get('source_file') or ''}"


def source_detail(match: SourceMatch) -> Dict[str, Any]:
    metadata = match.metadata
    source_type = metadata.get("source_type", "")
    if source_type == "catalog_pdf":
        source_kind = "PDF"
    elif source_type == "blog":
        source_kind = "Blog"
    elif source_type == "line":
        source_kind = "LINE"
    else:
        source_kind = source_type or "unknown"

    return {
        "id": match.id,
        "source_type": source_kind,
        "title": metadata.get("source_title") or metadata.get("source_file") or "",
        "url": metadata.get("source_url") or "",
        "file": metadata.get("source_file") or "",
        "page": metadata.get("source_page") or "",
        "date": metadata.get("source_date") or metadata.get("published_date") or "",
        "excerpt": metadata.get("source_excerpt") or match.content[:500],
        "distance": match.distance,
        "metadata": metadata,
        "content": match.content,
        "label": format_source_label(metadata),
    }


class QAEngine:
    def __init__(self) -> None:
        self.settings = get_settings()
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is missing. Copy .env.example to .env and set the key.")

        self.persist_directory = self.settings.vector_db_dir.resolve()
        self.chroma_persist_path = Path("vector_db")
        self.collection_name = PRODUCT_COLLECTION_NAME
        self.collection = None
        self.collection_count: Any = None
        self.debug_info: Dict[str, Any] = {
            "vector_db_path": str(self.persist_directory),
            "vector_db_exists": self.persist_directory.exists(),
            "collection_name": self.collection_name,
            "collection_count": None,
            "initialization_error": None,
        }

        print("[QAEngine] persist_directory:", self.persist_directory)
        print("[QAEngine] chroma_persist_path:", self.chroma_persist_path)
        print("[QAEngine] collection_name:", self.collection_name)

        self.client = OpenAI(api_key=self.settings.openai_api_key)
        self.embedding_function = OpenAIEmbeddingFunction(
            api_key=self.settings.openai_api_key,
            model_name=self.settings.openai_embedding_model,
        )
        self.chroma_client = None
        try:
            self.connect_collection()
        except Exception as exc:
            traceback.print_exc()
            self.debug_info["initialization_error"] = (
                f"{type(exc).__name__}: {exc}; "
                f"persist_directory={self.persist_directory}; "
                f"collection_name={self.collection_name}"
            )
            print("[QAEngine] initialization_error:", self.debug_info["initialization_error"])
            return
        print("[QAEngine] collection.count():", self.collection_count)
        if self.collection_count == 0:
            print("[QAEngine] Chroma collection 沒有資料")

    def connect_collection(self) -> None:
        self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_persist_path))
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )
        self.collection_count = self.collection.count()
        self.debug_info["collection_count"] = self.collection_count
        self.debug_info["initialization_error"] = None

    def refresh_collection_after_not_found(self) -> None:
        print("[QAEngine] Collection object appears stale. Reconnecting by name:", self.collection_name)
        self.connect_collection()

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[SourceMatch]:
        qtype = question_type(question)
        n_results = max(top_k or self.settings.top_k, self.settings.top_k * 4)
        if self.collection is None:
            raise RuntimeError(
                "QAEngine 尚未成功初始化 Chroma。"
                f"initialization_error={self.debug_info.get('initialization_error')}"
            )
        try:
            current_count = self.collection.count()
        except Exception as exc:
            if "does not exist" in str(exc) or "NotFoundError" in type(exc).__name__:
                traceback.print_exc()
                self.refresh_collection_after_not_found()
                current_count = self.collection.count()
            else:
                traceback.print_exc()
                raise
        self.debug_info["collection_count"] = current_count
        if current_count == 0:
            raise RuntimeError(
                f"Chroma collection 沒有資料。collection_name={self.collection_name}; "
                f"vector_db_path={self.persist_directory}"
            )

        try:
            results = self.collection.query(query_texts=[question], n_results=n_results)
        except Exception:
            exc = traceback.format_exc()
            print(exc)
            if "does not exist" in exc or "NotFoundError" in exc:
                self.refresh_collection_after_not_found()
                results = self.collection.query(query_texts=[question], n_results=n_results)
            else:
                raise

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        matches: List[SourceMatch] = []
        for item_id, content, metadata, distance in zip(ids, documents, metadatas, distances):
            metadata = metadata or {}
            matches.append(
                SourceMatch(
                    id=item_id,
                    content=content,
                    metadata=metadata,
                    distance=float(distance),
                    priority=source_priority(metadata, qtype),
                )
            )

        matches.sort(key=lambda item: (item.priority, item.distance))
        return matches[: top_k or self.settings.top_k]

    def build_context(self, matches: List[SourceMatch]) -> str:
        blocks = []
        for idx, match in enumerate(matches, start=1):
            metadata = match.metadata
            blocks.append(
                "\n".join(
                    [
                        f"[{idx}] {format_source_label(metadata)}",
                        f"source_type={metadata.get('source_type', '')}",
                        f"reviewed={metadata.get('reviewed', '')}",
                        f"model_no={metadata.get('model_no', '')}",
                        f"product_category={metadata.get('product_category', '')}",
                        match.content,
                    ]
                )
            )
        return "\n\n---\n\n".join(blocks)

    def answer(self, question: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        qtype = question_type(question)
        matches = self.retrieve(question, top_k=top_k)
        if not matches:
            return {"answer": NO_ANSWER, "sources": [], "status": "no_answer", "question_type": qtype}

        context = self.build_context(matches)
        system_prompt = load_prompt(
            self.settings.prompts_dir / "system_prompt.txt",
            "你是內部產品知識庫助理，只能根據知識庫內容回答。",
        )
        restricted_warning = ""
        if any(keyword in question for keyword in RESTRICTED_KEYWORDS):
            restricted_warning = "此問題涉及價格、庫存、交期或認證，若知識庫沒有明確資料，必須回答請洽 PM。"

        response = self.client.chat.completions.create(
            model=self.settings.openai_chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"問題類型：{qtype}\n"
                        f"{restricted_warning}\n\n"
                        "請只根據下列知識庫內容回答。若資料不足，請完全照這句回答："
                        f"「{NO_ANSWER}」。若來源互相矛盾，請明確回答：「{CONFLICT_ANSWER}」。\n\n"
                        f"使用者問題：{question}\n\n"
                        f"知識庫內容：\n{context}"
                    ),
                },
            ],
            temperature=0.1,
        )

        answer_text = (response.choices[0].message.content or "").strip()
        status = "no_answer" if NO_ANSWER in answer_text else "ok"
        if CONFLICT_ANSWER in answer_text:
            status = "conflict"

        return {
            "answer": answer_text or NO_ANSWER,
            "sources": [source_detail(match) for match in matches],
            "status": status,
            "question_type": qtype,
        }
