from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from tqdm import tqdm

from config import get_settings


BLOG_URL = "https://dancelight1987.blogspot.com/"
FEED_URL = "https://dancelight1987.blogspot.com/feeds/posts/default"
REQUEST_TIMEOUT = 30
USER_AGENT = "product-km-ai/1.0 (+internal knowledge ingestion)"

MODEL_RE = re.compile(
    r"\b(?:LED|OD|OA|AR|MR|RP|DLM|T5|T8|E27|E14|GU10|BR|PAR|PL|GA)[-_A-Z0-9]{2,}(?:[-_][A-Z0-9]{1,})*\b",
    re.IGNORECASE,
)


class BlogPost(BaseModel):
    title: str
    url: str
    published_date: Optional[str] = None
    updated_date: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    body_text: str = ""
    images: List[str] = Field(default_factory=list)
    links: List[str] = Field(default_factory=list)


@dataclass
class BlogIngestResult:
    chunks: List[Dict[str, object]]
    report_rows: List[Dict[str, object]]


def stable_id(*parts: object) -> str:
    raw = "|".join("" if part is None else str(part) for part in parts).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def requests_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def normalize_space(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_feed_value(data: Dict[str, object], key: str) -> str:
    value = data.get(key)
    if isinstance(value, dict):
        text = value.get("$t")
        return str(text or "")
    return str(value or "")


def fetch_blog_entries(max_posts: Optional[int] = None) -> List[Dict[str, object]]:
    session = requests_session()
    entries: List[Dict[str, object]] = []
    seen_urls: set[str] = set()
    start_index = 1
    page_size = 100

    while True:
        params = {"alt": "json", "max-results": page_size, "start-index": start_index}
        response = session.get(FEED_URL, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        feed = response.json().get("feed", {})
        page_entries = feed.get("entry", [])
        if not page_entries:
            break

        for entry in page_entries:
            url = alternate_url(entry)
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            entries.append(entry)
            if max_posts and len(entries) >= max_posts:
                return entries

        start_index += len(page_entries)
        total_results = int(extract_feed_value(feed.get("openSearch$totalResults", {}), "$t") or 0)
        if total_results and start_index > total_results:
            break
        if len(page_entries) < page_size:
            break

    return entries


def alternate_url(entry: Dict[str, object]) -> Optional[str]:
    for link in entry.get("link", []):
        if isinstance(link, dict) and link.get("rel") == "alternate":
            return str(link.get("href") or "")
    return None


def tags_from_entry(entry: Dict[str, object]) -> List[str]:
    tags = []
    for item in entry.get("category", []) or []:
        if isinstance(item, dict) and item.get("term"):
            tags.append(str(item["term"]))
    return list(dict.fromkeys(tags))


def clean_blog_html(html: str, base_url: str) -> tuple[str, List[str], List[str]]:
    soup = BeautifulSoup(html or "", "html.parser")

    for selector in [
        "script",
        "style",
        "noscript",
        "iframe[src*='facebook']",
        ".comments",
        "#comments",
        ".comment-thread",
        ".post-footer",
        ".post-share-buttons",
        ".share-buttons",
        ".blog-pager",
        "nav",
        "footer",
    ]:
        for node in soup.select(selector):
            node.decompose()

    images = []
    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src")
        if src:
            images.append(urljoin(base_url, src))
        alt = img.get("alt")
        if alt:
            img.replace_with(f"\n圖片說明：{alt}\n")

    links = []
    for link in soup.find_all("a", href=True):
        href = urljoin(base_url, link["href"])
        if is_relevant_link(href):
            links.append(href)
        link_text = link.get_text(" ", strip=True)
        if link_text and href:
            link.replace_with(f"{link_text} ({href})")

    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(["p", "div", "li", "tr", "h1", "h2", "h3", "h4"]):
        block.append("\n")

    body_text = normalize_space(soup.get_text("\n"))
    return body_text, list(dict.fromkeys(images)), list(dict.fromkeys(links))


def is_relevant_link(url: str) -> bool:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if not host:
        return True
    if "dancelight1987.blogspot.com" in host:
        return True
    if "blogger.googleusercontent.com" in host or "googleusercontent.com" in host:
        return True
    if "youtube.com" in host or "youtu.be" in host:
        return True
    return False


def fetch_post(entry: Dict[str, object], session: requests.Session) -> BlogPost:
    title = extract_feed_value(entry, "title")
    url = alternate_url(entry) or BLOG_URL
    published_date = extract_feed_value(entry, "published") or None
    updated_date = extract_feed_value(entry, "updated") or None
    tags = tags_from_entry(entry)

    feed_html = extract_feed_value(entry, "content")
    response = session.get(url, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    body_node = (
        soup.select_one(".post-body.entry-content")
        or soup.select_one(".post-body")
        or soup.select_one("article")
    )
    html = str(body_node) if body_node else feed_html
    body_text, images, links = clean_blog_html(html, url)

    if len(body_text) < 100 and feed_html:
        body_text, feed_images, feed_links = clean_blog_html(feed_html, url)
        images = list(dict.fromkeys([*images, *feed_images]))
        links = list(dict.fromkeys([*links, *feed_links]))

    return BlogPost(
        title=title,
        url=url,
        published_date=published_date,
        updated_date=updated_date,
        tags=tags,
        body_text=body_text,
        images=images,
        links=links,
    )


def extract_model_numbers(text: str) -> Optional[str]:
    ignored = {"BLOG", "HTML", "HTTP", "HTTPS", "YOUTUBE"}
    models = []
    for match in MODEL_RE.findall(text or ""):
        model = match.upper().strip("_-")
        if model in ignored or len(model) < 4:
            continue
        models.append(model)
    unique = list(dict.fromkeys(models))
    return ", ".join(unique) if unique else None


def infer_product_category(title: str, tags: Sequence[str], body_text: str) -> Optional[str]:
    joined = " ".join([title, *tags, body_text[:500]])
    categories = [
        "吸頂燈",
        "崁燈",
        "投光燈",
        "泛光燈",
        "壁燈",
        "草皮燈",
        "軌道燈",
        "吊燈",
        "餐吊燈",
        "燈泡",
        "燈管",
        "感應器",
        "智慧",
        "戶外燈",
        "地底燈",
    ]
    for category in categories:
        if category in joined:
            return category
    return tags[0] if tags else None


def infer_product_name(title: str, tags: Sequence[str]) -> Optional[str]:
    for tag in tags:
        if tag and not MODEL_RE.fullmatch(tag):
            return tag
    clean_title = re.sub(r"\s+", " ", title).strip()
    return clean_title[:80] if clean_title else None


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
            for start in range(0, len(paragraph), max(1, chunk_size - overlap)):
                chunk = paragraph[start : start + chunk_size].strip()
                if chunk:
                    chunks.append(chunk)
            current = ""

    if current:
        chunks.append(current)

    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped = [chunks[0]]
    for idx in range(1, len(chunks)):
        prefix = chunks[idx - 1][-overlap:].strip()
        overlapped.append(f"{prefix}\n{chunks[idx]}".strip())
    return overlapped


def chunk_post(post: BlogPost, chunk_size: int, overlap: int) -> List[Dict[str, object]]:
    model_no = extract_model_numbers(f"{post.title}\n{post.body_text}")
    product_category = infer_product_category(post.title, post.tags, post.body_text)
    product_name = infer_product_name(post.title, post.tags)
    chunks = split_text_into_chunks(post.body_text, chunk_size, overlap)
    rows = []

    for idx, chunk in enumerate(chunks, start=1):
        content_parts = [
            "來源：舞光 KM Blog",
            f"標題：{post.title}",
            f"日期：{post.published_date}" if post.published_date else None,
            f"標籤：{', '.join(post.tags)}" if post.tags else None,
            f"產品分類：{product_category}" if product_category else None,
            f"型號：{model_no}" if model_no else None,
            chunk,
        ]
        rows.append(
            {
                "id": stable_id("blog", post.url, idx, chunk[:80]),
                "source_type": "blog",
                "source_title": post.title,
                "source_url": post.url,
                "source_date": post.published_date,
                "published_date": post.published_date,
                "updated_date": post.updated_date,
                "tags": ", ".join(post.tags) if post.tags else None,
                "product_category": product_category,
                "product_name": product_name,
                "model_no": model_no,
                "chunk_index": idx,
                "images": json.dumps(post.images, ensure_ascii=False),
                "links": json.dumps(post.links, ensure_ascii=False),
                "content": "\n".join(part for part in content_parts if part),
            }
        )
    return rows


def write_jsonl(rows: Iterable[Dict[str, object]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def ingest_blog(max_posts: Optional[int] = None) -> Path:
    settings = get_settings()
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.raw_blog_dir.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    output_path = settings.processed_dir / "blog_chunks.jsonl"
    report_path = settings.reports_dir / "blog_ingest_report.csv"
    entries = fetch_blog_entries(max_posts=max_posts)
    session = requests_session()

    all_chunks: List[Dict[str, object]] = []
    report_rows: List[Dict[str, object]] = []
    seen_chunk_ids: set[str] = set()

    for entry in tqdm(entries, desc="Blog posts"):
        title = extract_feed_value(entry, "title")
        url = alternate_url(entry) or ""
        try:
            post = fetch_post(entry, session)
            chunks = chunk_post(post, settings.chunk_size, settings.chunk_overlap)
            new_chunks = [chunk for chunk in chunks if chunk["id"] not in seen_chunk_ids]
            for chunk in new_chunks:
                seen_chunk_ids.add(str(chunk["id"]))
            all_chunks.extend(new_chunks)
            report_rows.append(
                {
                    "title": post.title,
                    "url": post.url,
                    "published_date": post.published_date,
                    "updated_date": post.updated_date,
                    "tags": ", ".join(post.tags),
                    "chunk_count": len(new_chunks),
                    "body_char_count": len(post.body_text),
                    "image_count": len(post.images),
                    "link_count": len(post.links),
                    "status": "ok",
                    "error": None,
                    "ingested_at": now_iso(),
                }
            )
        except Exception as exc:
            report_rows.append(
                {
                    "title": title,
                    "url": url,
                    "published_date": extract_feed_value(entry, "published") or None,
                    "updated_date": extract_feed_value(entry, "updated") or None,
                    "tags": ", ".join(tags_from_entry(entry)),
                    "chunk_count": 0,
                    "body_char_count": 0,
                    "image_count": 0,
                    "link_count": 0,
                    "status": "error",
                    "error": str(exc),
                    "ingested_at": now_iso(),
                }
            )

    write_jsonl(all_chunks, output_path)
    pd.DataFrame(report_rows).to_csv(report_path, index=False, encoding="utf-8-sig")

    print(f"Blog chunks: {output_path} ({len(all_chunks)} rows)")
    print(f"Blog ingest report: {report_path} ({len(report_rows)} rows)")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Dancelight Blogger posts into RAG chunks.")
    parser.add_argument("--max-posts", type=int, default=None, help="Optional limit for testing.")
    args = parser.parse_args()
    ingest_blog(max_posts=args.max_posts)


if __name__ == "__main__":
    main()
