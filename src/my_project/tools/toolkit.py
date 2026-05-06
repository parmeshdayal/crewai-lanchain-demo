"""
crewai-langchain-demo/src/crewai-langchain-demo/tools/toolkit.py
==========================================
All 7 custom CrewAI tools integrated into crewai-langchain-demo
"""

import imaplib
import email
import json
import os
import requests
import asyncio
from typing import Type, Optional
from pydantic import BaseModel, Field
from crewai.tools import BaseTool


# ══════════════════════════════════════════════════════════════════════════════
# 1. GMAIL SEARCH TOOL
# ══════════════════════════════════════════════════════════════════════════════

class GmailSearchInput(BaseModel):
    query: str = Field(..., description="Keyword to search in email subject or body")
    max_results: int = Field(default=5, description="Max emails to return (1-20)")
    folder: str = Field(default="INBOX", description="Folder: INBOX, Sent, Drafts")

class GmailSearchTool(BaseTool):
    name: str = "Search Emails"
    description: str = (
        "Search Gmail inbox for emails matching a keyword. "
        "Use when you need to find emails about a topic, from a person, or with a specific subject. "
        "Returns sender, subject, date, and body preview."
    )
    args_schema: Type[BaseModel] = GmailSearchInput

    def _run(self, query: str, max_results: int = 5, folder: str = "INBOX") -> str:
        try:
            mail = imaplib.IMAP4_SSL(os.getenv("IMAP_HOST", "imap.gmail.com"))
            mail.login(os.getenv("EMAIL_ADDRESS"), os.getenv("EMAIL_PASSWORD"))
            mail.select(folder)
            _, ids_subject = mail.search(None, f'SUBJECT "{query}"')
            _, ids_body = mail.search(None, f'BODY "{query}"')
            all_ids = list(set(ids_subject[0].split() + ids_body[0].split()))[-max_results:]
            if not all_ids:
                return f"No emails found matching: '{query}'"
            results = []
            for msg_id in all_ids:
                _, data = mail.fetch(msg_id, "(RFC822)")
                raw = email.message_from_bytes(data[0][1])
                body = ""
                if raw.is_multipart():
                    for part in raw.walk():
                        if part.get_content_type() == "text/plain":
                            body = part.get_payload(decode=True).decode(errors="ignore")[:300]
                            break
                else:
                    body = raw.get_payload(decode=True).decode(errors="ignore")[:300]
                results.append(
                    f"From: {raw['From']}\nSubject: {raw['Subject']}\n"
                    f"Date: {raw['Date']}\nPreview: {body.strip()}\n{'─'*40}"
                )
            mail.logout()
            return f"Found {len(results)} email(s):\n\n" + "\n\n".join(results)
        except Exception as e:
            return f"Email search failed: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# 2. POSTGRES QUERY TOOL
# ══════════════════════════════════════════════════════════════════════════════

class PostgresQueryInput(BaseModel):
    query: str = Field(..., description="SQL SELECT query to run against the database")
    limit: int = Field(default=20, description="Max rows to return (1-100)")

class PostgresQueryTool(BaseTool):
    name: str = "Query Database"
    description: str = (
        "Run a SQL SELECT query against the Postgres database. "
        "Use to look up records, stats, or any stored data. "
        "Only SELECT queries allowed. Returns a formatted table."
    )
    args_schema: Type[BaseModel] = PostgresQueryInput

    def _run(self, query: str, limit: int = 20) -> str:
        if not query.strip().upper().startswith("SELECT"):
            return "❌ Only SELECT queries are allowed for safety."
        if "LIMIT" not in query.upper():
            query = f"{query.rstrip(';')} LIMIT {limit}"
        try:
            import asyncpg
            async def fetch():
                db_url = os.getenv("DATABASE_URL", "").replace("+asyncpg", "")
                conn = await asyncpg.connect(db_url)
                rows = await conn.fetch(query)
                await conn.close()
                return rows
            rows = asyncio.run(fetch())
            if not rows:
                return "Query returned no results."
            headers = list(rows[0].keys())
            lines = [" | ".join(headers), "-" * 60]
            for row in rows:
                lines.append(" | ".join(str(v) for v in row.values()))
            return f"Results ({len(rows)} rows):\n\n" + "\n".join(lines)
        except ImportError:
            return "Missing: pip install asyncpg"
        except Exception as e:
            return f"Database query failed: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# 3. EXTERNAL API CALLER TOOL
# ══════════════════════════════════════════════════════════════════════════════

class APICallerInput(BaseModel):
    url: str = Field(..., description="Full URL of the API endpoint")
    method: str = Field(default="GET", description="HTTP method: GET, POST, PUT, DELETE")
    headers: Optional[str] = Field(default=None, description="JSON string of headers e.g. '{\"Authorization\": \"Bearer token\"}'")
    body: Optional[str] = Field(default=None, description="JSON string of request body for POST/PUT")
    timeout: int = Field(default=10, description="Timeout in seconds")

class APICallerTool(BaseTool):
    name: str = "Call External API"
    description: str = (
        "Make HTTP requests to any external REST API. "
        "Use to fetch live data, call webhooks, or integrate third-party services. "
        "Supports GET, POST, PUT, DELETE with custom headers and body."
    )
    args_schema: Type[BaseModel] = APICallerInput

    def _run(self, url: str, method: str = "GET", headers: Optional[str] = None,
             body: Optional[str] = None, timeout: int = 10) -> str:
        try:
            parsed_headers = json.loads(headers) if headers else {}
            parsed_body = json.loads(body) if body else None
            response = requests.request(
                method=method.upper(), url=url,
                headers=parsed_headers, json=parsed_body, timeout=timeout
            )
            try:
                result = json.dumps(response.json(), indent=2)[:2000]
            except Exception:
                result = response.text[:2000]
            return f"Status: {response.status_code}\nURL: {url}\nResponse:\n{result}"
        except requests.Timeout:
            return f"Request timed out after {timeout}s"
        except Exception as e:
            return f"API call failed: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# 4. WEB SCRAPER TOOL
# ══════════════════════════════════════════════════════════════════════════════

class WebScraperInput(BaseModel):
    url: str = Field(..., description="Full URL of the web page to scrape")
    extract: str = Field(default="text", description="What to extract: 'text', 'links', or 'title'")

class WebScraperTool(BaseTool):
    name: str = "Scrape Web Page"
    description: str = (
        "Scrape and extract content from any public web page. "
        "Use to read articles, documentation, news, or research pages. "
        "Can return full text content, all links, or just the page title."
    )
    args_schema: Type[BaseModel] = WebScraperInput

    def _run(self, url: str, extract: str = "text") -> str:
        try:
            from bs4 import BeautifulSoup
            headers = {"User-Agent": "Mozilla/5.0 (compatible; CrewAI-Bot/1.0)"}
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            if extract == "title":
                return f"Title: {soup.title.string if soup.title else 'No title'}"
            elif extract == "links":
                links = [
                    f"{a.get_text(strip=True)} → {a['href']}"
                    for a in soup.find_all("a", href=True)[:30]
                    if a["href"].startswith("http") and a.get_text(strip=True)
                ]
                return f"Links ({len(links)}):\n" + "\n".join(links)
            else:
                lines = [l for l in soup.get_text(separator="\n", strip=True).splitlines() if l.strip()]
                return f"Content from {url}:\n\n" + "\n".join(lines)[:3000]
        except ImportError:
            return "Missing: pip install beautifulsoup4"
        except Exception as e:
            return f"Scraping failed: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# 5. SLACK NOTIFICATION TOOL
# ══════════════════════════════════════════════════════════════════════════════

class SlackNotifyInput(BaseModel):
    message: str = Field(..., description="Message text to send to Slack")
    channel: str = Field(default="#general", description="Slack channel e.g. #general, #alerts")
    emoji: str = Field(default=":robot_face:", description="Emoji icon for the message")

class SlackNotifyTool(BaseTool):
    name: str = "Send Slack Message"
    description: str = (
        "Send a message or alert to a Slack channel. "
        "Use to notify the team about results, errors, or completed tasks. "
        "Requires SLACK_WEBHOOK_URL in environment."
    )
    args_schema: Type[BaseModel] = SlackNotifyInput

    def _run(self, message: str, channel: str = "#general", emoji: str = ":robot_face:") -> str:
        webhook_url = os.getenv("SLACK_WEBHOOK_URL")
        if not webhook_url:
            return "❌ SLACK_WEBHOOK_URL not set in .env"
        try:
            payload = {
                "channel": channel, "icon_emoji": emoji,
                "username": "CrewAI Bot", "text": message,
            }
            response = requests.post(webhook_url, json=payload, timeout=10)
            return f"✅ Sent to {channel}" if response.status_code == 200 else f"❌ Slack error: {response.text}"
        except Exception as e:
            return f"Slack failed: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# 6. WHATSAPP TOOL (Twilio)
# ══════════════════════════════════════════════════════════════════════════════

class WhatsAppInput(BaseModel):
    message: str = Field(..., description="Message to send via WhatsApp")
    to_number: str = Field(..., description="Recipient number with country code e.g. +919876543210")

class WhatsAppNotifyTool(BaseTool):
    name: str = "Send WhatsApp Message"
    description: str = (
        "Send a WhatsApp message via Twilio. "
        "Use to notify users or send reports directly to a phone number. "
        "Requires TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_WHATSAPP_FROM in .env"
    )
    args_schema: Type[BaseModel] = WhatsAppInput

    def _run(self, message: str, to_number: str) -> str:
        sid = os.getenv("TWILIO_ACCOUNT_SID")
        token = os.getenv("TWILIO_AUTH_TOKEN")
        from_num = os.getenv("TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886")
        if not sid or not token:
            return "❌ Twilio credentials not set in .env"
        try:
            from twilio.rest import Client
            client = Client(sid, token)
            msg = client.messages.create(body=message, from_=from_num, to=f"whatsapp:{to_number}")
            return f"✅ WhatsApp sent to {to_number} (SID: {msg.sid})"
        except ImportError:
            return "Missing: pip install twilio"
        except Exception as e:
            return f"WhatsApp failed: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# 7. FILE READER TOOL (PDF / CSV / Excel)
# ══════════════════════════════════════════════════════════════════════════════

class FileReaderInput(BaseModel):
    file_path: str = Field(..., description="Path to the file to read (PDF, CSV, or Excel)")
    sheet_name: Optional[str] = Field(default=None, description="Excel sheet name (default: first sheet)")
    max_rows: int = Field(default=50, description="Max rows for CSV/Excel")

class FileReaderTool(BaseTool):
    name: str = "Read File"
    description: str = (
        "Read and extract content from PDF, CSV, or Excel (.xlsx) files. "
        "Use to analyze documents, spreadsheets, or reports uploaded by the user. "
        "Automatically detects file type from extension."
    )
    args_schema: Type[BaseModel] = FileReaderInput

    def _run(self, file_path: str, sheet_name: Optional[str] = None, max_rows: int = 50) -> str:
        if not os.path.exists(file_path):
            return f"❌ File not found: {file_path}"
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".pdf":
                try:
                    import pdfplumber
                    with pdfplumber.open(file_path) as pdf:
                        pages = [
                            f"[Page {i}]\n{page.extract_text().strip()}"
                            for i, page in enumerate(pdf.pages[:10], 1)
                            if page.extract_text()
                        ]
                        return f"PDF ({len(pdf.pages)} pages):\n\n" + "\n\n".join(pages)[:4000]
                except ImportError:
                    return "Missing: pip install pdfplumber"
            elif ext == ".csv":
                import csv
                rows = []
                with open(file_path, newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for i, row in enumerate(reader):
                        if i >= max_rows: break
                        rows.append(row)
                if not rows: return "CSV is empty."
                headers = list(rows[0].keys())
                lines = [" | ".join(headers), "-" * 60]
                for row in rows:
                    lines.append(" | ".join(str(v) for v in row.values()))
                return f"CSV ({len(rows)} rows):\n\n" + "\n".join(lines)
            elif ext in [".xlsx", ".xls"]:
                try:
                    import openpyxl
                    wb = openpyxl.load_workbook(file_path, data_only=True)
                    sheet = wb[sheet_name] if sheet_name else wb.active
                    rows = list(sheet.iter_rows(values_only=True))[:max_rows + 1]
                    if not rows: return "Excel sheet is empty."
                    lines = [" | ".join(str(c) if c is not None else "" for c in row) for row in rows]
                    return f"Excel '{sheet.title}' ({len(rows)} rows):\n\n" + "\n".join(lines)
                except ImportError:
                    return "Missing: pip install openpyxl"
            else:
                with open(file_path, encoding="utf-8") as f:
                    return f"File content:\n\n{f.read(4000)}"
        except Exception as e:
            return f"File reading failed: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# 8. CHROMADB SEARCH TOOL
# ══════════════════════════════════════════════════════════════════════════════

class ChromaSearchInput(BaseModel):
    query: str = Field(..., description="Natural language query to search in the vector knowledge base")
    k: int = Field(default=5, description="Number of similar results to return")
    collection: Optional[str] = Field(default=None, description="ChromaDB collection name")

class ChromaSearchTool(BaseTool):
    name: str = "Search Knowledge Base"
    description: str = (
        "Semantic search in the ChromaDB vector knowledge base. "
        "Use to find relevant documents, past research, or stored knowledge "
        "that relates to the current topic or question. Returns ranked results."
    )
    args_schema: Type[BaseModel] = ChromaSearchInput

    def _run(self, query: str, k: int = 5, collection: Optional[str] = None) -> str:
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
            host = os.getenv("CHROMA_HOST", "localhost")
            port = int(os.getenv("CHROMA_PORT", "8001"))
            col_name = collection or os.getenv("CHROMA_COLLECTION", "knowledge_base")
            client = chromadb.HttpClient(host=host, port=port)
            col = client.get_or_create_collection(col_name)
            model = SentenceTransformer("all-MiniLM-L6-v2")
            embedding = model.encode([query]).tolist()
            results = col.query(query_embeddings=embedding, n_results=min(k, 20))
            docs = results.get("documents", [[]])[0]
            distances = results.get("distances", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            if not docs:
                return f"No results found for: {query}"
            output = [f"Top {len(docs)} results for: '{query}'\n"]
            for i, (doc, dist, meta) in enumerate(zip(docs, distances, metadatas), 1):
                score = round(1 - dist, 3)
                source = meta.get("source", "unknown") if meta else "unknown"
                output.append(f"[{i}] Score: {score}\nSource: {source}\nContent: {doc[:400]}\n{'─'*40}")
            return "\n".join(output)
        except Exception as e:
            return f"ChromaDB search failed: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# EXPORT — ready to import in crew.py
# ══════════════════════════════════════════════════════════════════════════════

gmail_search_tool      = GmailSearchTool()
postgres_query_tool    = PostgresQueryTool()
api_caller_tool        = APICallerTool()
web_scraper_tool       = WebScraperTool()
slack_notify_tool      = SlackNotifyTool()
whatsapp_notify_tool   = WhatsAppNotifyTool()
file_reader_tool       = FileReaderTool()
chroma_search_tool     = ChromaSearchTool()

ALL_TOOLS = [
    gmail_search_tool,
    postgres_query_tool,
    api_caller_tool,
    web_scraper_tool,
    slack_notify_tool,
    whatsapp_notify_tool,
    file_reader_tool,
    chroma_search_tool,
]
