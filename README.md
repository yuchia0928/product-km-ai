# 展晟照明／舞光產品知識庫

這是一套內部產品知識庫問答系統。業務可以透過 Streamlit 網頁輸入產品問題，系統會從 LINE 群組 Q&A、舞光 KM Blog、產品目錄 PDF 建立的 Chroma 向量資料庫中檢索資料，再用 OpenAI 產生回答並附上來源。

## 資料來源

- LINE 群組匯出 txt：`data/raw_line_exports/`
- 舞光 KM Blog：`https://dancelight1987.blogspot.com/`
- 產品目錄 PDF：`data/catalog_pdfs/`
- 處理後 chunks：`data/processed/`
- 人工複核資料：`data/review_needed/`
- 匯入報告：`data/reports/`
- Chroma 向量資料庫：`vector_db/`

## 本機安裝

建議使用 Python 3.10 以上版本。

```bash
cd product-km-ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

建立本機 `.env`：

```bash
copy .env.example .env
```

`.env` 至少需要：

```env
OPENAI_API_KEY=你的 OpenAI API Key
APP_PASSWORD=內部查詢網頁密碼
```

API Key 與密碼只放在 `.env` 或雲端環境變數，不要寫進程式碼，也不要提交到 GitHub。

## 匯入資料

### 1. 放入 LINE txt

把 LINE 群組匯出的 `.txt` 放入：

```text
data/raw_line_exports/
```

執行：

```bash
python line_ingest.py
```

輸出：

```text
data/processed/line_qa_knowledge_base.csv
data/processed/line_chunks.jsonl
data/review_needed/line_review_needed.csv
```

### 2. 放入 PDF 目錄

把產品目錄 PDF 放入：

```text
data/catalog_pdfs/
```

執行：

```bash
python catalog_pdf_ingest.py
```

輸出：

```text
data/processed/catalog_chunks.jsonl
data/processed/catalog_products.csv
data/reports/catalog_ingest_report.csv
```

### 3. 同步 Blog

執行：

```bash
python blog_ingest.py
```

輸出：

```text
data/processed/blog_chunks.jsonl
data/reports/blog_ingest_report.csv
```

### 4. 一次匯入全部資料

```bash
python ingest_all.py
```

這會依序匯入 LINE、Blog、PDF，並建立或更新 Chroma 向量資料庫。

## 建立向量資料庫

如果只要重新建立向量資料庫：

```bash
python build_vector_db.py
```

系統會讀取：

```text
data/processed/line_chunks.jsonl
data/processed/blog_chunks.jsonl
data/processed/catalog_chunks.jsonl
```

並輸出到：

```text
vector_db/
```

目前 Chroma collection 固定使用：

```text
product_km_chunks
```

## 啟動 Streamlit 網頁

本機執行：

```bash
streamlit run app.py
```

網頁功能：

- 使用 APP_PASSWORD 密碼保護
- 輸入產品問題
- 顯示 AI 回答
- 顯示引用來源
- 顯示查詢紀錄
- 查不到資料時顯示「目前知識庫沒有足夠資料，請洽 PM」

## Render 部署流程

### 1. 上傳到 GitHub

部署前請確認不要提交 `.env`。本專案的 `.gitignore` 已排除：

```text
.env
__pycache__/
.streamlit/secrets.toml
```

如果希望 Render 上線後可以直接查詢，請把已建立好的 `vector_db/` 一起提交到 GitHub。這樣 Render 啟動時不需要重新執行 `build_vector_db.py`。

### 2. 建立 Render Web Service

在 Render 建立新的 Web Service，連接 GitHub repository。

建議設定：

```text
Runtime: Python
Build Command: pip install -r requirements.txt
Start Command: bash start.sh
```

`start.sh` 會執行：

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

### 3. 設定 Environment Variables

Render 不需要 `.env` 檔，請在 Render 後台的 Environment Variables 設定：

```env
OPENAI_API_KEY=你的 OpenAI API Key
APP_PASSWORD=內部查詢網頁密碼
```

可選設定：

```env
OPENAI_CHAT_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
CHROMA_COLLECTION_NAME=product_km_chunks
TOP_K=6
```

### 4. 部署後檢查

部署完成後開啟 Render 提供的網址，輸入 `APP_PASSWORD`，測試一個已知可回答的產品問題。

如果查詢失敗，請到 Render Logs 檢查錯誤訊息。正式網頁只會顯示友善錯誤，不會把 traceback 顯示給業務。

## 更新知識庫

本機更新流程：

1. 放入新的 LINE txt 或 PDF。
2. 執行 `python ingest_all.py`，或分別執行 `line_ingest.py`、`blog_ingest.py`、`catalog_pdf_ingest.py`。
3. 執行 `python build_vector_db.py`。
4. 確認本機 `streamlit run app.py` 查詢正常。
5. 提交更新後的程式與 `vector_db/` 到 GitHub。
6. Render 重新部署後即可使用新版知識庫。

## 回答規則

- 規格、尺寸、瓦數、色溫、流明等正式資料，優先引用 PDF 目錄。
- 安裝、異常、情境問題，優先引用 Blog 與 PM 已審核回答。
- 過去 PM 回答紀錄，優先引用 LINE Q&A。
- 不得自行推測規格、價格、庫存、交期、認證。
- 找不到答案時回答：「目前知識庫沒有足夠資料，請洽 PM」。
- 資料來源互相矛盾時回答：「資料來源不一致，需 PM 確認」。
- 每次回答都要附來源。
