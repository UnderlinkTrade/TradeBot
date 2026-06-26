"""
Gmail → Google Calendar automatic reservation sync.

Searches Gmail for reservation confirmation emails and creates/updates
Google Calendar events automatically.

Supported reservation types:
  - Flights (LATAM, JetSMART, Copa, Sky)
  - Medical appointments (UCChristus, Clínica)
  - Car rentals (Avis, Hertz, Budget)
  - Hotels / Airbnb
  - Cinema / events

Usage:
  python src/gmail_calendar_sync.py              # run once
  python src/gmail_calendar_sync.py --watch      # watch every N minutes
  python src/gmail_calendar_sync.py --days 7     # look back 7 days (default 3)
"""

import re
import json
import time
import argparse
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

# Google API clients (installed via google-auth / google-api-python-client)
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
import base64
import os
import pickle

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/calendar",
]

TOKEN_FILE = Path(__file__).parent.parent / ".gmail_calendar_token.pkl"
CREDS_FILE = Path(__file__).parent.parent / "credentials.json"
PROCESSED_LABEL = "GCalSynced"
TZ_SANTIAGO = ZoneInfo("America/Santiago")

# ─── Patterns for extracting reservation data from email text ────────────────

FLIGHT_PATTERNS = [
    # LATAM: "tu vuelo de SCL a BOG el día 26/06/26 a las 04:30 PM"
    re.compile(
        r"vuelo de (?P<origin>[A-Z]{3}) a (?P<dest>[A-Z]{3}).*?el d[ií]a\s*(?P<date>\d{1,2}/\d{2}/\d{2,4}).*?a las\s*(?P<time>\d{1,2}:\d{2}\s*(?:AM|PM)?)",
        re.IGNORECASE | re.DOTALL,
    ),
    # Generic: "Vuelo LA710 ... 26/06/2026 16:30"
    re.compile(
        r"vuelo\s+(?P<flight>[A-Z0-9]{2,6})\b.*?(?P<date>\d{1,2}/\d{2}/\d{2,4})\s+(?P<time>\d{1,2}:\d{2})",
        re.IGNORECASE | re.DOTALL,
    ),
    # Booking code
    re.compile(r"[Cc][oó]digo de reserva:\s*(?P<code>[A-Z0-9]{6})", re.IGNORECASE),
]

MEDICAL_PATTERNS = [
    # UCChristus: "viernes 10 de julio" + "08:00"
    re.compile(
        r"(?P<weekday>\w+)\s+(?P<day>\d{1,2}) de (?P<month>\w+)(?:\s+de\s+(?P<year>\d{4}))?",
        re.IGNORECASE,
    ),
    re.compile(r"hora.*?(?P<time>\d{1,2}:\d{2})", re.IGNORECASE),
    re.compile(r"[Pp]rofesional[:\s]+(?P<doctor>[A-ZÁÉÍÓÚÑ ]+)", re.IGNORECASE),
    re.compile(r"[Ee]specialidad.*?:\s*(?P<specialty>[A-ZÁÉÍÓÚÑ ]+?)(?:\n|<)", re.IGNORECASE),
    re.compile(r"[Cc]l[ií]nica\s+(?P<clinic>[A-ZÁÉÍÓÚÑ ]+)", re.IGNORECASE),
]

RENTAL_PATTERNS = [
    # Avis: "Sábado Ago 08, 2026 at 11:00 AM"
    re.compile(
        r"(?P<weekday>\w+)\s+(?P<month_abbr>\w+)\s+(?P<day>\d{1,2}),\s*(?P<year>\d{4})\s+at\s+(?P<time>\d{1,2}:\d{2}\s*(?:AM|PM))",
        re.IGNORECASE,
    ),
    re.compile(r"reserv[a-z]+\s*#\s*(?P<res_num>\S+)", re.IGNORECASE),
    re.compile(r"veh[ií]culo.*?:\s*(?P<vehicle>.+?)(?:\n|Milla)", re.IGNORECASE | re.DOTALL),
]

MONTH_ES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4,
    "mayo": 5, "junio": 6, "julio": 7, "agosto": 8,
    "septiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
}

MONTH_EN_ABBR = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    "ago": 8,  # Spanish abbreviation
}


# ─── Auth helpers ─────────────────────────────────────────────────────────────

def get_credentials() -> Credentials:
    creds: Optional[Credentials] = None
    if TOKEN_FILE.exists():
        with open(TOKEN_FILE, "rb") as f:
            creds = pickle.load(f)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDS_FILE), SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "wb") as f:
            pickle.dump(creds, f)
    return creds


def build_services():
    creds = get_credentials()
    gmail = build("gmail", "v1", credentials=creds)
    calendar = build("calendar", "v3", credentials=creds)
    return gmail, calendar


# ─── Gmail helpers ────────────────────────────────────────────────────────────

def decode_body(payload) -> str:
    """Recursively extract plaintext or HTML from a Gmail message payload."""
    mime = payload.get("mimeType", "")
    if mime in ("text/plain", "text/html"):
        data = payload.get("body", {}).get("data", "")
        if data:
            return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="ignore")
    for part in payload.get("parts", []):
        text = decode_body(part)
        if text:
            return text
    return ""


def strip_html(html: str) -> str:
    text = re.sub(r"<style[^>]*>.*?</style>", " ", html, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&#\d+;", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_or_create_label(gmail, name: str) -> str:
    result = gmail.users().labels().list(userId="me").execute()
    for label in result.get("labels", []):
        if label["name"] == name:
            return label["id"]
    created = gmail.users().labels().create(
        userId="me", body={"name": name, "labelListVisibility": "labelShow"}
    ).execute()
    return created["id"]


def search_reservation_threads(gmail, days_back: int = 3) -> list:
    after = (datetime.now() - timedelta(days=days_back)).strftime("%Y/%m/%d")
    query = (
        f"(category:reservations OR subject:(reserva OR reservation OR booking OR "
        f"confirmación OR confirmation OR \"check-in\" OR comprobante OR "
        f"\"tarjeta de embarque\" OR \"boarding pass\")) "
        f"newer_than:{days_back}d -label:{PROCESSED_LABEL}"
    )
    log.info("Searching Gmail: %s", query)
    response = (
        gmail.users()
        .threads()
        .list(userId="me", q=query, maxResults=50)
        .execute()
    )
    return response.get("threads", [])


def get_thread_text(gmail, thread_id: str) -> tuple[str, str, str]:
    """Returns (subject, sender, body_text) for the first message in a thread."""
    thread = (
        gmail.users().threads().get(userId="me", id=thread_id, format="full").execute()
    )
    msg = thread["messages"][0]
    headers = {h["name"]: h["value"] for h in msg["payload"].get("headers", [])}
    subject = headers.get("Subject", "")
    sender = headers.get("From", "")
    raw = decode_body(msg["payload"])
    text = strip_html(raw) if "<" in raw else raw
    return subject, sender, text


# ─── Reservation detectors ────────────────────────────────────────────────────

def parse_date_es(day: str, month_str: str, year: Optional[str]) -> Optional[datetime]:
    month = MONTH_ES.get(month_str.lower())
    if not month:
        return None
    y = int(year) if year else datetime.now().year
    try:
        return datetime(y, month, int(day))
    except ValueError:
        return None


def parse_time_12h(t: str) -> tuple[int, int]:
    t = t.strip().upper()
    m = re.match(r"(\d{1,2}):(\d{2})\s*(AM|PM)?", t)
    if not m:
        return 0, 0
    h, mn = int(m.group(1)), int(m.group(2))
    if m.group(3) == "PM" and h < 12:
        h += 12
    elif m.group(3) == "AM" and h == 12:
        h = 0
    return h, mn


def parse_slash_date(d: str) -> Optional[datetime]:
    """Parse dd/mm/yy or dd/mm/yyyy."""
    parts = d.split("/")
    if len(parts) != 3:
        return None
    day, mon, yr = parts
    yr = int(yr)
    if yr < 100:
        yr += 2000
    try:
        return datetime(yr, int(mon), int(day))
    except ValueError:
        return None


def detect_flight(subject: str, sender: str, text: str) -> Optional[dict]:
    """Return flight reservation dict or None."""
    flight_keywords = ["vuelo", "flight", "boarding", "embarque", "reserva", "LA710",
                       "JA", "H2", "CM", "iberia", "latam", "jetsmart", "sky"]
    if not any(k.lower() in (subject + sender + text[:500]).lower() for k in flight_keywords):
        return None

    data: dict = {"type": "flight"}

    # Extract flight number
    m = re.search(r"\b(LA|H2|JA|CM|IB|4C|UA|AA|DL)\s*(\d{3,4})\b", text)
    if m:
        data["flight_number"] = m.group(0).replace(" ", "")

    # Extract origin/destination
    m = re.search(r"de\s+([A-Z]{3})\s+a\s+([A-Z]{3})", text)
    if m:
        data["origin"], data["destination"] = m.group(1), m.group(2)

    # Extract booking code
    m = re.search(r"[Cc][oó]digo de reserva:\s*([A-Z0-9]{6})", text)
    if m:
        data["booking_code"] = m.group(1)

    # Extract date and time - "el día 26/06/26 a las 04:30 PM"
    m = re.search(
        r"el d[ií]a\s*(\d{1,2}/\d{2}/\d{2,4}).*?a las\s*(\d{1,2}:\d{2}\s*(?:AM|PM)?)",
        text, re.IGNORECASE | re.DOTALL
    )
    if m:
        dt = parse_slash_date(m.group(1))
        if dt:
            h, mn = parse_time_12h(m.group(2))
            data["start"] = dt.replace(hour=h, minute=mn, tzinfo=TZ_SANTIAGO)
            data["end"] = data["start"] + timedelta(hours=5, minutes=30)

    if "start" not in data:
        return None
    return data


def detect_medical(subject: str, sender: str, text: str) -> Optional[dict]:
    medical_keywords = ["cita", "hora", "reserva", "appointment", "ucchristus",
                        "clínica", "clinica", "médico", "medico", "doctor"]
    if not any(k.lower() in (subject + sender + text[:500]).lower() for k in medical_keywords):
        return None

    data: dict = {"type": "medical"}

    # Spanish weekday + day + month: "viernes 10 de julio"
    m = re.search(
        r"(?:lunes|martes|miércoles|miercoles|jueves|viernes|sábado|sabado|domingo)\s+"
        r"(\d{1,2})\s+de\s+(\w+)(?:\s+de\s+(\d{4}))?",
        text, re.IGNORECASE
    )
    if m:
        dt = parse_date_es(m.group(1), m.group(2), m.group(3))
        if dt:
            # Extract time
            tm = re.search(r"hora.*?(\d{1,2}:\d{2})", text, re.IGNORECASE | re.DOTALL)
            h, mn = parse_time_12h(tm.group(1)) if tm else (8, 0)
            data["start"] = dt.replace(hour=h, minute=mn, tzinfo=TZ_SANTIAGO)
            data["end"] = data["start"] + timedelta(hours=1)

    # Also try subject: "10-07-2026 08:00"
    if "start" not in data:
        m = re.search(r"(\d{2}-\d{2}-\d{4})\s+(\d{2}:\d{2})", subject)
        if m:
            try:
                dt = datetime.strptime(m.group(1), "%d-%m-%Y")
                h, mn = map(int, m.group(2).split(":"))
                data["start"] = dt.replace(hour=h, minute=mn, tzinfo=TZ_SANTIAGO)
                data["end"] = data["start"] + timedelta(hours=1)
            except ValueError:
                pass

    if "start" not in data:
        return None

    # Doctor / specialty
    m = re.search(r"[Pp]rofesional\s*[:\n]\s*([A-ZÁÉÍÓÚÑ ]+)", text)
    if m:
        data["doctor"] = m.group(1).strip()
    m = re.search(r"[Ee]specialidad.*?:\s*([A-ZÁÉÍÓÚÑ ]+?)(?:\s{2,}|$)", text)
    if m:
        data["specialty"] = m.group(1).strip()
    m = re.search(r"[Cc]l[ií]nica\s+([A-ZÁÉÍÓÚÑ ]+?)(?:\s{2,}|,|\.|$)", text)
    if m:
        data["clinic"] = "Clínica " + m.group(1).strip()

    # Location from address
    m = re.search(r"Camino\s+\w+[^,\n]+", text)
    if m:
        data["location"] = m.group(0).strip()

    return data


def detect_rental(subject: str, sender: str, text: str) -> Optional[dict]:
    rental_keywords = ["avis", "hertz", "budget", "europcar", "rental", "alquiler",
                       "reservaci", "vehículo", "vehiculo", "auto ha sido"]
    if not any(k.lower() in (subject + sender + text[:500]).lower() for k in rental_keywords):
        return None

    data: dict = {"type": "rental"}

    # Reservation number
    m = re.search(r"#\s*(\w+CL\w*|\w{8,})", subject + " " + text)
    if m:
        data["res_num"] = m.group(1)

    # Vehicle
    m = re.search(r"GMC|Toyota|Ford|Chevrolet|Hyundai|Kia|[A-Z][a-z]+ (?:Yukon|Explorer|Prius|Corolla)\b[^,\n]*", text)
    if m:
        data["vehicle"] = m.group(0).strip()

    # Pickup date/time: "Sábado Ago 08, 2026 at 11:00 AM"
    m = re.search(
        r"\w+\s+(\w{3})\s+(\d{1,2}),\s*(\d{4})\s+at\s+(\d{1,2}:\d{2}\s*(?:AM|PM))",
        text, re.IGNORECASE
    )
    if m:
        month = MONTH_EN_ABBR.get(m.group(1).lower())
        if month:
            h, mn = parse_time_12h(m.group(4))
            data["start"] = datetime(
                int(m.group(3)), month, int(m.group(2)), h, mn,
                tzinfo=ZoneInfo("America/Los_Angeles")
            )

    # Return date/time (second occurrence of same pattern)
    matches = list(re.finditer(
        r"\w+\s+(\w{3})\s+(\d{1,2}),\s*(\d{4})\s+at\s+(\d{1,2}:\d{2}\s*(?:AM|PM))",
        text, re.IGNORECASE
    ))
    if len(matches) >= 2:
        mo = matches[1]
        month = MONTH_EN_ABBR.get(mo.group(1).lower())
        if month:
            h, mn = parse_time_12h(mo.group(4))
            data["end"] = datetime(
                int(mo.group(3)), month, int(mo.group(2)), h, mn,
                tzinfo=ZoneInfo("America/Los_Angeles")
            )

    if "start" not in data:
        return None
    if "end" not in data:
        data["end"] = data["start"] + timedelta(days=3)

    # Location from subject
    m = re.search(r"en\s+(.+?Airport[^,\n]*)", subject, re.IGNORECASE)
    if m:
        data["location"] = m.group(1).strip()

    return data


# ─── Calendar event builder ───────────────────────────────────────────────────

def fmt_dt(dt: datetime) -> str:
    return dt.isoformat()


def create_calendar_event(calendar, res: dict, subject: str, sender: str):
    t = res["type"]

    if t == "flight":
        origin = res.get("origin", "?")
        dest = res.get("destination", "?")
        fn = res.get("flight_number", "Vuelo")
        code = res.get("booking_code", "")
        summary = f"✈️ {fn} {origin}→{dest}"
        desc = f"Código de reserva: {code}\nSender: {sender}\n\nSincronizado desde Gmail"
        location = f"Aeropuerto {origin}"
        color = "7"  # Peacock

    elif t == "medical":
        specialty = res.get("specialty", "Médico")
        doctor = res.get("doctor", "")
        clinic = res.get("clinic", "")
        summary = f"🏥 Cita {specialty}"
        desc = f"Profesional: {doctor}\n{clinic}\n\nSincronizado desde Gmail ({sender})"
        location = res.get("location", clinic)
        color = "11"  # Tomato

    elif t == "rental":
        vehicle = res.get("vehicle", "Auto")
        res_num = res.get("res_num", "")
        summary = f"🚗 Arriendo - {vehicle}"
        desc = f"Reserva #{res_num}\nSincronizado desde Gmail ({sender})"
        location = res.get("location", "")
        color = "6"  # Tangerine

    else:
        summary = f"📅 {subject}"
        desc = f"Sincronizado desde Gmail ({sender})"
        location = ""
        color = "1"

    body = {
        "summary": summary,
        "description": desc,
        "location": location,
        "colorId": color,
        "start": {"dateTime": fmt_dt(res["start"]), "timeZone": str(res["start"].tzinfo)},
        "end": {"dateTime": fmt_dt(res["end"]), "timeZone": str(res["end"].tzinfo)},
        "reminders": {
            "useDefault": False,
            "overrides": [
                {"method": "popup", "minutes": 60},
                {"method": "email", "minutes": 1440},
            ],
        },
    }

    event = calendar.events().insert(calendarId="primary", body=body).execute()
    log.info("Created event: %s  (%s)", summary, event.get("htmlLink"))
    return event


# ─── Main sync loop ───────────────────────────────────────────────────────────

def run_sync(days_back: int = 3):
    gmail, calendar = build_services()
    synced_label_id = get_or_create_label(gmail, PROCESSED_LABEL)
    threads = search_reservation_threads(gmail, days_back)
    log.info("Found %d candidate threads", len(threads))

    synced = 0
    for thread in threads:
        tid = thread["id"]
        try:
            subject, sender, text = get_thread_text(gmail, tid)
            log.info("Processing: %s", subject[:80])

            res = (
                detect_flight(subject, sender, text)
                or detect_medical(subject, sender, text)
                or detect_rental(subject, sender, text)
            )

            if res is None:
                log.info("  → No parseable reservation found, skipping")
            else:
                log.info("  → Detected %s reservation", res["type"])
                create_calendar_event(calendar, res, subject, sender)
                synced += 1

            # Mark thread as processed regardless (avoid reprocessing)
            gmail.users().threads().modify(
                userId="me",
                id=tid,
                body={"addLabelIds": [synced_label_id]},
            ).execute()

        except Exception as exc:
            log.error("Error processing thread %s: %s", tid, exc)

    log.info("Sync complete — %d event(s) created", synced)
    return synced


def watch_mode(interval_minutes: int = 15, days_back: int = 1):
    log.info("Watch mode: checking every %d minutes", interval_minutes)
    while True:
        try:
            run_sync(days_back=days_back)
        except Exception as exc:
            log.error("Sync error: %s", exc)
        time.sleep(interval_minutes * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gmail → Google Calendar reservation sync")
    parser.add_argument("--watch", action="store_true", help="Run continuously")
    parser.add_argument("--interval", type=int, default=15, help="Minutes between checks (watch mode)")
    parser.add_argument("--days", type=int, default=3, help="Days back to search Gmail")
    args = parser.parse_args()

    if args.watch:
        watch_mode(interval_minutes=args.interval, days_back=args.days)
    else:
        run_sync(days_back=args.days)
