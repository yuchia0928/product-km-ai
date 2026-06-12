from __future__ import annotations

import traceback
from datetime import datetime

import streamlit as st

from config import get_settings
from qa_engine import NO_ANSWER, QAEngine


st.set_page_config(page_title="展晟照明／舞光產品知識庫", page_icon="💡", layout="wide")


def init_session_state() -> None:
    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("query_history", [])


def password_gate() -> bool:
    settings = get_settings()
    if not settings.app_password:
        st.error("系統尚未設定內部查詢密碼，請通知系統管理者。")
        return False

    if st.session_state.authenticated:
        return True

    st.title("展晟照明／舞光產品知識庫")
    st.caption("請先登入後使用內部產品知識查詢。")
    password = st.text_input("內部查詢密碼", type="password")

    if st.button("登入", type="primary"):
        if password == settings.app_password:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("密碼錯誤，請重新輸入。")
    return False


@st.cache_resource
def load_engine() -> QAEngine:
    return QAEngine()


def render_source(source: dict, index: int) -> None:
    label = source.get("label") or f"來源 {index}"
    with st.expander(f"{index}. {label}"):
        source_type = source.get("source_type") or ""

        if source_type == "Blog" and source.get("url"):
            st.markdown(f"文章：[{source.get('title') or source.get('url')}]({source.get('url')})")
        elif source_type == "PDF":
            st.write(f"PDF：{source.get('file') or source.get('title')}")
            if source.get("page"):
                st.write(f"頁碼：{source.get('page')}")
        elif source_type == "LINE":
            if source.get("date"):
                st.write(f"日期：{source.get('date')}")
            if source.get("title"):
                st.write(f"群組／來源：{source.get('title')}")

        st.text_area("來源片段", source.get("excerpt") or source.get("content") or "", height=160, disabled=True)


def render_history() -> None:
    st.subheader("查詢紀錄")
    if not st.session_state.query_history:
        st.caption("尚無查詢紀錄。")
        return

    for item in reversed(st.session_state.query_history[-10:]):
        title = f"{item['time']} | {item['question']}"
        with st.expander(title):
            if item.get("status") == "no_answer":
                st.warning(NO_ANSWER)
            elif item.get("status") == "conflict":
                st.error(item["answer"])
            else:
                st.write(item["answer"])


def handle_query_error(exc: Exception) -> None:
    traceback.print_exc()
    st.error("查詢暫時失敗，請稍後再試或通知 PM／系統管理者。")


def main() -> None:
    init_session_state()
    if not password_gate():
        return

    st.title("展晟照明／舞光產品知識庫")
    st.caption("整合 LINE 群組 Q&A、舞光 KM Blog 與產品目錄 PDF。")

    with st.sidebar:
        st.subheader("資料來源")
        st.write("LINE 群組 Q&A")
        st.write("舞光 KM Blog")
        st.write("產品目錄 PDF")
        if st.button("清除查詢紀錄"):
            st.session_state.query_history = []
            st.rerun()

    question = st.text_area(
        "請輸入產品問題",
        height=120,
        placeholder="例如：OD-4137 的驅動規格是什麼？這個燈具安裝時要注意什麼？",
    )
    submit = st.button("查詢", type="primary")

    if submit:
        if not question.strip():
            st.warning("請先輸入問題。")
        else:
            with st.spinner("正在查詢知識庫..."):
                try:
                    result = load_engine().answer(question.strip())
                except Exception as exc:
                    handle_query_error(exc)
                    result = None

            if result:
                st.subheader("AI 回答")
                if result["status"] == "no_answer":
                    st.warning(result["answer"])
                elif result["status"] == "conflict":
                    st.error(result["answer"])
                else:
                    st.write(result["answer"])

                st.subheader("引用來源")
                if result["sources"]:
                    for idx, source in enumerate(result["sources"], start=1):
                        render_source(source, idx)
                else:
                    st.caption("沒有可引用來源。")

                st.session_state.query_history.append(
                    {
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "question": question.strip(),
                        "answer": result["answer"],
                        "status": result["status"],
                    }
                )

    render_history()


if __name__ == "__main__":
    main()
