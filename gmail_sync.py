"""Gmail sync module — reads Santander payment emails and writes to gastos_familiar.xlsx."""
import base64
import json
import logging
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

from bs4 import BeautifulSoup
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import openpyxl

# ─── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

TOKEN_PATH = DATA_DIR / "token.json"
PROCESSED_IDS_PATH = DATA_DIR / "processed_ids.json"
GASTOS_PATH = DATA_DIR / "gastos_familiar.xlsx"
PENDING_PATH = DATA_DIR / "pending_txns.json"
LOCK_PATH = DATA_DIR / "sync.lock"
LOG_PATH = LOGS_DIR / "gmail_sync.log"

# ─── Constants ────────────────────────────────────────────────────────────────
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
MAX_EMAILS_PER_RUN = 50

CATEGORY_RULES = [
    (r"jumbo|lider|unimarc|santa isabel|tottus", "Supermercado"),
    (r"falabella|ripley|paris|zara|h&m|adidas|nike", "Ropa"),
    (r"uber|cabify|metro|bip|shell|copec|petrobras", "Transporte"),
    (r"netflix|spotify|steam|hbo|disney|apple", "Entretenimiento"),
    (r"clinica|farmacia|cruz verde|salcobrand|medico|dental", "Salud"),
    (r"colegio|universidad|jardin|nachi|dunalastair", "Educación"),
    (r"entel|movistar|vtr|claro|gtd|luz|agua|gas|metrogas", "Servicios"),
    (r"rappi|pedidosya|uber eats|dominos|mcdonalds|cafe|restaurant", "Restaurante"),
    (r"arriendo|caf\b|dividendo|condominio|administracion", "Vivienda"),
]

log = logging.getLogger("gmail_sync")


# ─── Auth ─────────────────────────────────────────────────────────────────────

def get_gmail_service():
    """Build authenticated Gmail API service. Fails fast if token is missing."""
    if not TOKEN_PATH.exists():
        raise RuntimeError(
            "Ejecuta primero el flujo de autenticación OAuth — "
            f"no se encontró {TOKEN_PATH}"
        )
    creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), GMAIL_SCOPES)
    return build("gmail", "v1", credentials=creds)


# ─── Persistence ──────────────────────────────────────────────────────────────

def load_processed_ids() -> set:
    if not PROCESSED_IDS_PATH.exists():
        return set()
    with open(PROCESSED_IDS_PATH) as f:
        return set(json.load(f))


def save_processed_ids(ids: set) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    with open(PROCESSED_IDS_PATH, "w") as f:
        json.dump(list(ids), f, indent=2)


def read_lock() -> dict | None:
    if not LOCK_PATH.exists():
        return None
    with open(LOCK_PATH) as f:
        return json.load(f)


def write_lock(data: dict) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    with open(LOCK_PATH, "w") as f:
        json.dump(data, f, indent=2)


# ─── Gmail fetch ──────────────────────────────────────────────────────────────

def fetch_message_ids(service, query: str, max_results: int) -> list[str]:
    response = service.users().messages().list(
        userId="me", q=query, maxResults=max_results
    ).execute()
    return [m["id"] for m in response.get("messages", [])]


def get_email_html(service, msg_id: str) -> str:
    msg = service.users().messages().get(
        userId="me", id=msg_id, format="full"
    ).execute()

    def _extract(payload: dict) -> str:
        if payload.get("mimeType") == "text/html":
            data = payload.get("body", {}).get("data", "")
            return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="replace")
        for part in payload.get("parts", []):
            result = _extract(part)
            if result:
                return result
        return ""

    return _extract(msg.get("payload", {}))


# ─── Parsing ──────────────────────────────────────────────────────────────────

def parse_santander_email(html: str) -> dict | None:
    """
    Extract transaction fields from a Santander notification email.
    Returns None when required fields (date or amount) are missing.
    """
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator="\n")

    date_match = re.search(r"realizada el\s+(\d{2}/\d{2}/\d{4})", text, re.IGNORECASE)
    if not date_match:
        return None

    amount_match = re.search(r"\$\s*([\d\.]+)", text)
    if not amount_match:
        return None

    try:
        monto = int(amount_match.group(1).replace(".", ""))
    except ValueError:
        return None

    nombre_match = re.search(
        r"Datos de destino.*?Nombre\s*\n?\s*(.+?)(?:\n|RUT)",
        text, re.IGNORECASE | re.DOTALL,
    )
    nombre = nombre_match.group(1).strip() if nombre_match else ""
    if not nombre:
        fallback = re.search(r"Nombre\s*\n\s*(.+)", text, re.IGNORECASE)
        nombre = fallback.group(1).strip() if fallback else ""

    rut_match = re.search(r"RUT\s*\n?\s*([\d\.\-kK]+)", text, re.IGNORECASE)
    rut = rut_match.group(1).strip() if rut_match else ""

    banco_match = re.search(r"Banco\s*\n?\s*(.+)", text, re.IGNORECASE)
    banco = banco_match.group(1).strip() if banco_match else ""

    return {
        "fecha": date_match.group(1),
        "monto": monto,
        "destinatario": nombre,
        "rut": rut,
        "banco": banco,
    }


# ─── Categorization ───────────────────────────────────────────────────────────

def categorize(destinatario: str, rut: str) -> str:
    for pattern, category in CATEGORY_RULES:
        if re.search(pattern, destinatario, re.IGNORECASE):
            return category
    return "Transferencia" if rut else "Otro"


# ─── Excel ────────────────────────────────────────────────────────────────────

def _load_existing_rows(ws) -> set:
    """Return (fecha, monto_str, destinatario) tuples already present in sheet."""
    existing = set()
    for row in ws.iter_rows(min_row=2, values_only=True):
        fecha, destinatario, _, _, monto_clp = (row[i] for i in range(5))
        if fecha and monto_clp and destinatario:
            existing.add((str(fecha), str(monto_clp), str(destinatario)))
    return existing


def _open_wb_with_retry(path: Path):
    for attempt in range(3):
        try:
            return openpyxl.load_workbook(str(path))
        except PermissionError:
            if attempt == 2:
                raise
            log.warning(
                "Archivo .xlsx bloqueado, reintentando en 10s (intento %d/3)…", attempt + 1
            )
            time.sleep(10)


def _save_wb_with_retry(wb, path: Path) -> bool:
    backup = path.parent / f"{path.stem}_backup_{datetime.now().strftime('%Y%m%d')}{path.suffix}"
    for attempt in range(3):
        try:
            if path.exists():
                shutil.copy2(path, backup)
            wb.save(str(path))
            return True
        except PermissionError:
            if attempt == 2:
                return False
            log.warning(
                "No se pudo guardar .xlsx (bloqueado), reintentando en 10s (intento %d/3)…",
                attempt + 1,
            )
            time.sleep(10)
    return False


def _save_pending(transactions: list[dict]) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    existing: list = []
    if PENDING_PATH.exists():
        with open(PENDING_PATH) as f:
            existing = json.load(f)
    existing.extend(transactions)
    with open(PENDING_PATH, "w") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)


def load_and_clear_pending() -> list[dict]:
    if not PENDING_PATH.exists():
        return []
    with open(PENDING_PATH) as f:
        pending = json.load(f)
    PENDING_PATH.unlink()
    return pending


def write_transactions(transactions: list[dict]) -> tuple[int, int]:
    """
    Append new transactions to gastos_familiar.xlsx.
    Returns (new_written, skipped_duplicates).
    Falls back to pending_txns.json if the file is locked.
    """
    if not transactions:
        return 0, 0

    processed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if GASTOS_PATH.exists():
        try:
            wb = _open_wb_with_retry(GASTOS_PATH)
        except PermissionError:
            log.error(
                "No se pudo abrir el .xlsx tras 3 reintentos. Guardando en pending_txns.json"
            )
            _save_pending(transactions)
            return 0, 0
    else:
        wb = openpyxl.Workbook()
        if "Sheet" in wb.sheetnames:
            del wb["Sheet"]

    if "Gastos" not in wb.sheetnames:
        ws = wb.create_sheet("Gastos")
        ws.append(["Fecha", "Destinatario", "RUT", "Banco", "Monto CLP", "Categoría", "Fuente", "Procesado_en"])
    else:
        ws = wb["Gastos"]

    existing = _load_existing_rows(ws)
    new_written = skipped = 0

    for txn in transactions:
        key = (txn["fecha"], str(txn["monto"]), txn["destinatario"])
        if key in existing:
            skipped += 1
            continue
        ws.append([
            txn["fecha"],
            txn["destinatario"],
            txn["rut"],
            txn["banco"],
            txn["monto"],
            categorize(txn["destinatario"], txn["rut"]),
            "Gmail-Auto",
            processed_at,
        ])
        existing.add(key)
        new_written += 1

    if not _save_wb_with_retry(wb, GASTOS_PATH):
        log.error(
            "No se pudo guardar el .xlsx tras 3 reintentos. Guardando en pending_txns.json"
        )
        _save_pending(transactions)
        return 0, 0

    return new_written, skipped


# ─── Main entry point ─────────────────────────────────────────────────────────

def run_sync() -> dict:
    """
    Run one sync cycle. Returns a result dict with:
    emails_found, new_transactions, skipped, error.
    """
    result = {"emails_found": 0, "new_transactions": 0, "skipped": 0, "error": None}

    try:
        service = get_gmail_service()
    except RuntimeError as exc:
        result["error"] = str(exc)
        return result

    processed_ids = load_processed_ids()

    queries = [
        "from:mensajeria@santander.cl subject:Comprobante",
        "from:mensajeria@santander.cl newer_than:2d",
    ]
    all_ids: set[str] = set()
    for query in queries:
        try:
            all_ids.update(fetch_message_ids(service, query, MAX_EMAILS_PER_RUN))
        except HttpError as exc:
            if exc.resp.status == 429:
                log.error("Gmail API rate limit (429). No se reintentará en esta ejecución.")
                result["error"] = "rate_limit_429"
                return result
            raise

    new_ids = [mid for mid in all_ids if mid not in processed_ids]
    result["emails_found"] = len(new_ids)

    transactions: list[dict] = []
    for msg_id in new_ids[:MAX_EMAILS_PER_RUN]:
        try:
            html = get_email_html(service, msg_id)
            txn = parse_santander_email(html)
            if txn:
                transactions.append(txn)
            processed_ids.add(msg_id)
        except HttpError as exc:
            if exc.resp.status == 429:
                log.error(
                    "Gmail API rate limit (429) al descargar mensaje %s. Deteniendo.", msg_id
                )
                result["error"] = "rate_limit_429"
                break
            log.error("Error en messageId=%s: %s", msg_id, exc)
            processed_ids.add(msg_id)
        except Exception as exc:  # noqa: BLE001
            log.error("Error de parsing en messageId=%s: %s", msg_id, exc)
            processed_ids.add(msg_id)

    pending = load_and_clear_pending()
    if pending:
        log.info(
            "Procesando %d transacciones pendientes de ejecuciones anteriores.", len(pending)
        )
        transactions = pending + transactions

    new_written, skipped = write_transactions(transactions)
    result["new_transactions"] = new_written
    result["skipped"] = skipped

    save_processed_ids(processed_ids)
    return result
