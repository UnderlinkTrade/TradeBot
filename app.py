"""FastAPI app — exposes Gmail sync status and manual trigger endpoints."""
import logging
import threading
from datetime import datetime, timedelta

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from gmail_sync import LOCK_PATH, LOG_PATH, read_lock, write_lock
from scheduler import minutes_since_last_run, run_with_backoff

app = FastAPI(title="Family Expenses API", version="1.0.0")
log = logging.getLogger("api")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _next_sync_iso() -> str:
    now = datetime.now()
    next_run = now.replace(hour=23, minute=30, second=0, microsecond=0)
    if now >= next_run:
        next_run += timedelta(days=1)
    return next_run.isoformat(timespec="seconds")


def _do_sync_background() -> None:
    result = run_with_backoff()
    if not result.get("error"):
        write_lock({
            "last_success": datetime.now().isoformat(timespec="seconds"),
            "last_result": result,
        })


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/api/sync/status")
def sync_status():
    """Return the last sync result and next scheduled run."""
    lock = read_lock()

    if lock is None:
        return JSONResponse({
            "last_sync": None,
            "status": "never",
            "emails_processed": 0,
            "new_transactions": 0,
            "next_sync": _next_sync_iso(),
        })

    last_result = lock.get("last_result", {})
    status = "error" if last_result.get("error") else "ok"

    return JSONResponse({
        "last_sync": lock.get("last_success"),
        "status": status,
        "emails_processed": last_result.get("emails_found", 0),
        "new_transactions": last_result.get("new_transactions", 0),
        "next_sync": _next_sync_iso(),
    })


@app.post("/api/sync/trigger", status_code=202)
def trigger_sync():
    """Trigger an immediate manual sync. Returns 429 if run in the last 30 minutes."""
    mins = minutes_since_last_run()
    if mins is not None and mins < 30:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Sincronización ejecutada hace {mins:.1f} minutos. "
                "Espera al menos 30 minutos entre ejecuciones manuales."
            ),
        )

    thread = threading.Thread(target=_do_sync_background, daemon=True)
    thread.start()

    return JSONResponse(
        {
            "message": "Sincronización iniciada en segundo plano.",
            "started_at": datetime.now().isoformat(timespec="seconds"),
        },
        status_code=202,
    )
