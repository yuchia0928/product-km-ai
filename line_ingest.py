from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from config import get_settings


OUTPUT_COLUMNS = [
    "id",
    "source_type",
    "source_title",
    "source_file",
    "source_date",
    "questioner",
    "question",
    "answerer",
    "answer",
    "product_category",
    "product_name",
    "model_no",
    "issue_type",
    "keywords",
    "confidence_score",
    "reviewed",
    "source_excerpt",
    "content",
]

ISSUE_TYPES = [
    "規格問題",
    "安裝問題",
    "報價問題",
    "庫存問題",
    "交期問題",
    "替代品建議",
    "異常/客訴",
    "認證問題",
    "其他",
]

MEDIA_OR_SYSTEM_MESSAGES = {
    "圖片",
    "照片",
    "影片",
    "貼圖",
    "語音訊息",
    "檔案",
    "位置資訊",
    "聯絡資訊",
}

LOW_VALUE_MESSAGES = {
    "ok",
    "okay",
    "好",
    "好的",
    "好喔",
    "好哦",
    "收到",
    "了解",
    "瞭解",
    "謝謝",
    "感謝",
    "thanks",
    "thank you",
    "3q",
    "早安",
    "午安",
    "晚安",
    "麻煩了",
    "辛苦了",
}

QUESTION_PATTERNS = [
    r"請問",
    r"客人?(?:問|詢問)",
    r"詢問",
    r"是否",
    r"能否",
    r"可否",
    r"有沒有",
    r"有嗎",
    r"嗎[？?]?$",
    r"[？?]",
    r"怎麼",
    r"如何",
    r"為什麼",
    r"原因",
    r"哪[一幾]?款",
    r"幾W",
    r"幾瓦",
    r"何時",
    r"什麼時候",
]

ANSWER_CUES = [
    "可以",
    "不可",
    "不能",
    "建議",
    "目前",
    "預計",
    "已經",
    "沒有",
    "需要",
    "不用",
    "可用",
    "正常",
    "異常",
    "原因",
    "規格",
    "尺寸",
    "電壓",
    "瓦",
    "W",
    "V",
    "IP",
    "認證",
    "報告",
    "到貨",
    "庫存",
    "交期",
    "有貨",
    "沒貨",
    "牌價",
    "報價",
]

STRONG_ANSWER_CUES = [
    "可以",
    "不可",
    "不能",
    "建議",
    "目前",
    "預計",
    "已經",
    "沒有",
    "需要",
    "不用",
    "可用",
    "正常",
    "異常",
    "到貨",
    "庫存",
    "交期",
    "牌價",
    "報價",
]

MESSAGE_START_CUES = [
    "@",
    "請問",
    "客人",
    "客問",
    "詢問",
    "目前",
    "預計",
    "可以",
    "不可",
    "不能",
    "建議",
    "收到",
    "謝謝",
    "感謝",
    "圖片",
    "照片",
    "影片",
    "貼圖",
    "語音訊息",
    "檔案",
]

PM_NAME_HINTS = [
    "品妤",
    "香香",
    "Shirley",
    "宥嘉",
    "阿嘉",
    "詠生",
    "Fei",
    "麗如",
    "黃心怡",
    "商品",
    "PM",
]

SALES_NAME_HINTS = [
    "展晟",
    "允晟",
    "立晟",
    "南展",
    "北展",
    "業務",
    "小蔡",
    "小凌",
    "竺櫻",
    "小歆",
]

DATE_RE = re.compile(r"^(?P<year>\d{4})[./-](?P<month>\d{1,2})[./-](?P<day>\d{1,2})")
MESSAGE_RE = re.compile(r"^(?P<hour>\d{1,2}):(?P<minute>\d{2})\s+(?P<body>.+)$")
MODEL_RE = re.compile(
    r"\b(?:[A-Z]{1,5}|[A-Z]{1,5}-[A-Z]{1,5})[-_]?[A-Z0-9]{2,}(?:[-_][A-Z0-9]{1,})*\b",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://\S+")


@dataclass
class LineMessage:
    source_file: str
    source_title: str
    line_no: int
    sent_at: datetime
    speaker: str
    message: str
    raw_text: str


def read_text_with_fallback(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp950", "big5"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_line_export(path: Path) -> List[LineMessage]:
    current_date: Optional[date] = None
    messages: List[LineMessage] = []
    pending: Optional[LineMessage] = None

    for line_no, raw_line in enumerate(read_text_with_fallback(path).splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            if pending:
                pending.message = f"{pending.message}\n"
                pending.raw_text = f"{pending.raw_text}\n"
            continue

        date_match = DATE_RE.match(line)
        if date_match:
            current_date = date(
                int(date_match.group("year")),
                int(date_match.group("month")),
                int(date_match.group("day")),
            )
            continue

        message_match = MESSAGE_RE.match(line)
        if message_match and current_date:
            hour = int(message_match.group("hour"))
            minute = int(message_match.group("minute"))
            speaker, message = split_speaker_and_message(message_match.group("body"))
            pending = LineMessage(
                source_file=path.name,
                source_title=path.stem,
                line_no=line_no,
                sent_at=datetime.combine(current_date, time(hour, minute)),
                speaker=speaker,
                message=message.strip(),
                raw_text=line,
            )
            messages.append(pending)
            continue

        if pending:
            pending.message = f"{pending.message}\n{line}".strip()
            pending.raw_text = f"{pending.raw_text}\n{line}".strip()

    return messages


def split_speaker_and_message(body: str) -> Tuple[str, str]:
    body = body.strip()
    if "已收回訊息" in body:
        return body.replace("已收回訊息", "").strip() or "Unknown", "已收回訊息"
    if "已加入群組" in body or "已建立" in body or "已將" in body:
        token = body.split(" ", 1)[0]
        return token, body[len(token) :].strip()

    cue_positions = [body.find(cue) for cue in MESSAGE_START_CUES if body.find(cue) > 0]
    if cue_positions:
        idx = min(cue_positions)
        prefix = body[:idx].strip()
        model_match = MODEL_RE.search(prefix)
        if model_match:
            speaker = prefix[: model_match.start()].strip()
            message = body[model_match.start() :].strip()
            if speaker and message:
                return speaker, message
        return body[:idx].strip(), body[idx:].strip()

    parts = body.split()
    if len(parts) == 1:
        return "Unknown", body

    for idx in range(1, min(len(parts), 5)):
        candidate_message = " ".join(parts[idx:])
        if is_probable_message_start(candidate_message):
            return " ".join(parts[:idx]).strip(), candidate_message.strip()

    return parts[0].strip(), " ".join(parts[1:]).strip()


def is_probable_message_start(text: str) -> bool:
    if not text:
        return False
    if text in MEDIA_OR_SYSTEM_MESSAGES:
        return True
    if any(text.startswith(cue) for cue in MESSAGE_START_CUES):
        return True
    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in QUESTION_PATTERNS):
        return True
    if MODEL_RE.search(text):
        return True
    return False


def normalize_text(text: str) -> str:
    text = URL_RE.sub("", text)
    text = re.sub(r"@\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_qa_text(text: str) -> str:
    text = re.sub(r"@\S+", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_meaningful_message(message: LineMessage) -> bool:
    text = normalize_text(message.message)
    lower_text = text.lower()

    if not text:
        return False
    if text in MEDIA_OR_SYSTEM_MESSAGES:
        return False
    if text == "已收回訊息":
        return False
    if any(marker in text for marker in ("已加入群組", "已建立", "已將", "相簿刪除")):
        return False
    if any(marker in text for marker in ("按錯", "誤發", "傳錯", "收回")):
        return False
    if lower_text in LOW_VALUE_MESSAGES:
        return False
    if len(text) <= 3 and not MODEL_RE.search(text):
        return False
    if re.fullmatch(r"[\W_]+", text):
        return False
    if re.fullmatch(r".*\.(?:jpg|jpeg|png|gif|mp4|mov|pdf|rar|zip|xlsx?|docx?)", text, flags=re.IGNORECASE):
        return False
    return True


def is_question(message: LineMessage) -> bool:
    text = normalize_text(message.message)
    if not is_meaningful_message(message):
        return False
    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in QUESTION_PATTERNS):
        return True
    if MODEL_RE.search(text) and any(word in text for word in ("規格", "尺寸", "IP", "認證", "庫存", "報價", "交期")):
        return True
    return False


def is_likely_answer(message: LineMessage) -> bool:
    text = normalize_text(message.message)
    if not is_meaningful_message(message):
        return False
    if not looks_like_pm(message.speaker):
        return any(cue in text for cue in STRONG_ANSWER_CUES) or text.startswith("應該")
    if any(cue in text for cue in ANSWER_CUES):
        return True
    if MODEL_RE.search(text) and len(text) >= 8:
        return True
    if re.search(r"\d+\s*(?:W|V|K|天|週|月|年|元)", text, flags=re.IGNORECASE):
        return True
    return looks_like_pm(message.speaker) and len(text) >= 4 and not is_question(message)


def classify_issue_type(text: str) -> str:
    rules = [
        ("異常/客訴", ["客訴", "異常", "不良", "故障", "閃", "不亮", "維修", "壞", "問題批"]),
        ("認證問題", ["認證", "證書", "報告", "IP", "BSMI", "節能標章", "安規"]),
        ("報價問題", ["報價", "牌價", "價格", "開盤", "折", "多少錢"]),
        ("庫存問題", ["庫存", "有貨", "沒貨", "到貨了", "現貨"]),
        ("交期問題", ["交期", "何時", "什麼時候", "幾天", "工作天", "出貨", "到貨"]),
        ("替代品建議", ["類似款", "替代", "可用", "建議", "哪款", "幾W", "幾瓦"]),
        ("安裝問題", ["安裝", "施工", "出線盒", "預埋盒", "接線", "迴路", "開關", "重置"]),
        ("規格問題", ["規格", "尺寸", "材質", "色溫", "電壓", "瓦", "W", "V", "晶片", "驅動", "面寬"]),
    ]
    for issue_type, keywords in rules:
        if any(keyword.lower() in text.lower() for keyword in keywords):
            return issue_type
    return "其他"


def extract_model_numbers(text: str) -> Optional[str]:
    ignored = {"WIFI", "LINE", "LED", "IES", "EDM", "PDF", "FACE", "ID", "IP", "CREE", "PH", "BOX"}
    models = []
    for match in MODEL_RE.findall(text):
        model = match.upper().strip("_-")
        if model in ignored:
            continue
        if len(model) < 4:
            continue
        models.append(model)
    unique = list(dict.fromkeys(models))
    return ", ".join(unique) if unique else None


def extract_keywords(text: str, model_no: Optional[str], issue_type: str) -> Optional[str]:
    candidates = []
    if model_no:
        candidates.extend([item.strip() for item in model_no.split(",")])
    candidates.append(issue_type)

    for keyword in [
        "規格",
        "安裝",
        "報價",
        "庫存",
        "交期",
        "替代",
        "客訴",
        "認證",
        "材質",
        "尺寸",
        "晶片",
        "驅動",
        "IP",
        "色溫",
        "投光燈",
        "崁燈",
        "軌道燈",
        "條燈",
    ]:
        if keyword in text:
            candidates.append(keyword)

    unique = [item for item in dict.fromkeys(candidates) if item and item != "其他"]
    return ", ".join(unique) if unique else None


def looks_like_pm(name: str) -> bool:
    return any(hint.lower() in name.lower() for hint in PM_NAME_HINTS)


def looks_like_sales(name: str) -> bool:
    return any(hint.lower() in name.lower() for hint in SALES_NAME_HINTS)


def confidence_score(question: LineMessage, answers: Sequence[LineMessage]) -> float:
    joined_answer = "\n".join(answer.message for answer in answers)
    combined = f"{question.message}\n{joined_answer}"
    score = 0.35

    if is_question(question):
        score += 0.18
    if answers and all(answer.speaker != question.speaker for answer in answers):
        score += 0.08
    if answers and any(is_likely_answer(answer) for answer in answers):
        score += 0.16
    if answers and any(looks_like_pm(answer.speaker) for answer in answers):
        score += 0.08
    if looks_like_sales(question.speaker):
        score += 0.04
    if extract_model_numbers(combined):
        score += 0.05
    if classify_issue_type(combined) != "其他":
        score += 0.04
    if answers:
        minutes = (answers[0].sent_at - question.sent_at).total_seconds() / 60
        if 0 <= minutes <= 180:
            score += 0.05
        elif minutes > 1440:
            score -= 0.08
    if len(normalize_text(joined_answer)) < 4:
        score -= 0.2

    return round(max(0.0, min(score, 0.98)), 2)


def make_id(source_file: str, question: LineMessage, answers: Sequence[LineMessage]) -> str:
    answer_lines = "|".join(f"{answer.line_no}:{answer.message}" for answer in answers)
    raw = f"line|{source_file}|{question.line_no}|{question.message}|{answer_lines}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def build_content(question: str, answer: str, model_no: Optional[str], issue_type: str, keywords: Optional[str]) -> str:
    parts = [
        "來源：LINE 群組問答",
        f"問題類型：{issue_type}",
        f"型號：{model_no}" if model_no else None,
        f"關鍵字：{keywords}" if keywords else None,
        f"問題：{question}",
        f"回答：{answer}",
    ]
    return "\n".join(part for part in parts if part)


def row_from_pair(question: LineMessage, answers: Sequence[LineMessage]) -> Dict[str, object]:
    question_text = clean_qa_text(question.message)
    answer_text = clean_qa_text("\n".join(answer.message for answer in answers))
    answerer = " / ".join(dict.fromkeys(answer.speaker for answer in answers))
    source_excerpt = "\n".join([question.raw_text, *[answer.raw_text for answer in answers]]).strip()
    combined_text = f"{question_text}\n{answer_text}"
    issue_type = classify_issue_type(combined_text)
    model_no = extract_model_numbers(combined_text)
    keywords = extract_keywords(combined_text, model_no, issue_type)
    confidence = confidence_score(question, answers)

    return {
        "id": make_id(question.source_file, question, answers),
        "source_type": "line",
        "source_title": question.source_title,
        "source_file": question.source_file,
        "source_date": question.sent_at.date().isoformat(),
        "questioner": question.speaker or None,
        "question": question_text or None,
        "answerer": answerer or None,
        "answer": answer_text or None,
        "product_category": None,
        "product_name": None,
        "model_no": model_no,
        "issue_type": issue_type,
        "keywords": keywords,
        "confidence_score": confidence,
        "reviewed": False,
        "source_excerpt": source_excerpt,
        "content": build_content(question_text, answer_text, model_no, issue_type, keywords),
    }


def pair_questions_and_answers(messages: Sequence[LineMessage]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    qa_rows: List[Dict[str, object]] = []
    review_rows: List[Dict[str, object]] = []
    pending_question: Optional[LineMessage] = None
    pending_context: List[LineMessage] = []

    for message in messages:
        if not is_meaningful_message(message):
            continue

        if is_question(message):
            if pending_question:
                review_rows.append(row_from_pair(pending_question, pending_context))
            if looks_like_pm(message.speaker):
                review_rows.append(row_from_pair(message, []))
                pending_question = None
                pending_context = []
                continue
            pending_question = message
            pending_context = []
            continue

        if pending_question:
            age = message.sent_at - pending_question.sent_at
            if age < timedelta(0):
                continue
            if age > timedelta(hours=48):
                review_rows.append(row_from_pair(pending_question, pending_context))
                pending_question = None
                pending_context = []
                continue
            if message.speaker == pending_question.speaker and not looks_like_pm(message.speaker):
                pending_question.message = f"{pending_question.message}\n{message.message}".strip()
                pending_question.raw_text = f"{pending_question.raw_text}\n{message.raw_text}".strip()
                continue
            if is_likely_answer(message):
                pending_context.append(message)

                next_is_enough = len(pending_context) >= 2 or confidence_score(pending_question, pending_context) >= 0.75
                if next_is_enough:
                    qa_rows.append(row_from_pair(pending_question, pending_context))
                    pending_question = None
                    pending_context = []

    if pending_question:
        review_rows.append(row_from_pair(pending_question, pending_context))

    final_qa_rows: List[Dict[str, object]] = []
    for row in qa_rows:
        if float(row["confidence_score"]) < 0.75:
            review_rows.append(row)
        else:
            final_qa_rows.append(row)

    review_rows = [row for row in review_rows if row.get("question")]
    return final_qa_rows, review_rows


def write_jsonl(rows: Iterable[Dict[str, object]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def ingest_line_exports(input_dir: Optional[Path] = None) -> Path:
    settings = get_settings()
    raw_dir = input_dir or settings.raw_line_exports_dir
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.review_needed_dir.mkdir(parents=True, exist_ok=True)

    all_qa_rows: List[Dict[str, object]] = []
    all_review_rows: List[Dict[str, object]] = []

    for path in sorted(raw_dir.glob("*.txt")):
        messages = parse_line_export(path)
        qa_rows, review_rows = pair_questions_and_answers(messages)
        all_qa_rows.extend(qa_rows)
        all_review_rows.extend(review_rows)

    knowledge_base_path = settings.processed_dir / "line_qa_knowledge_base.csv"
    chunks_path = settings.processed_dir / "line_chunks.jsonl"
    review_path = settings.review_needed_dir / "line_review_needed.csv"

    qa_df = pd.DataFrame(all_qa_rows, columns=OUTPUT_COLUMNS)
    review_df = pd.DataFrame(all_review_rows, columns=OUTPUT_COLUMNS)

    qa_df.to_csv(knowledge_base_path, index=False, encoding="utf-8-sig")
    review_df.to_csv(review_path, index=False, encoding="utf-8-sig")
    write_jsonl(all_qa_rows, chunks_path)

    print(f"LINE Q&A knowledge base: {knowledge_base_path} ({len(qa_df)} rows)")
    print(f"LINE vector chunks: {chunks_path} ({len(qa_df)} rows)")
    print(f"Review needed: {review_path} ({len(review_df)} rows)")
    return knowledge_base_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse LINE txt exports into product Q&A knowledge chunks.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Folder containing LINE .txt exports. Defaults to data/raw_line_exports/.",
    )
    args = parser.parse_args()
    ingest_line_exports(args.input_dir)


if __name__ == "__main__":
    main()
