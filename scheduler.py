"""Daily APScheduler for Gmail sync — runs at 23:30 Chile time."""
import logging
import logging.handlers
import time
from datetime import datetime
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

import gmail_sync
from gmail_sync import LOCK_PATH, LOG_PATH, LOGS_DIR, run_sync, read_lock, write_lock

# ─── Logging ──────────────────────────────────────────────────────────────────
LOGS_DIR.mkdir(exist_ok=True)

_file_handler = logging.handlers.RotatingFileHandler(
    LOG_PATH, maxBytes=5 * 1024 * 1024, backupCount=3
)
_file_handler.setFormatter(
    logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
)
logging.basicConfig(level=logging.INFO, handlers=[_file_handler, logging.StreamHandler()])
log = logging.getLogger("scheduler")


# ─── Lock helpers ─────────────────────────────────────────────────────────────

def minutes_since_last_run() -> float | None:
    lock = read_lock()
    if not lock or "last_success" not in lock:
        return None
    last = datetime.fromisoformat(lock["last_success"])
    return (datetime.now() - last).total_seconds() / 60


# ─── Backoff runner ───────────────────────────────────────────────────────────

def run_with_backoff() -> dict:
    """Run sync with exponential backoff: 5 min → 15 min, max 2 retries."""
    delays = [5 * 60, 15 * 60]
    result: dict = {}
    for attempt in range(3):
        result = run_sync()
        if not result.get("error") or result["error"] == "rate_limit_429":
            return result
        if attempt < len(delays):
            wait = delays[attempt]
            log.warning(
                "Sync falló (intento %d/3), reintentando en %ds… error=%s",
                attempt + 1, wait, result["error"],
            )
            time.sleep(wait)
    log.error("Sync falló tras 3 intentos. error=%s", result.get("error"))
    return result


# ─── Scheduled job ────────────────────────────────────────────────────────────

def scheduled_job() -> None:
    mins = minutes_since_last_run()
    if mins is not None and mins < 60:
        log.info(
            "STATUS=SKIPPED | Ejecución saltada: ya corrió hace %.1f minutos.", mins
        )
        return

    log.info("STATUS=STARTING | Iniciando sincronización Gmail…")
    result = run_with_backoff()
    now_iso = datetime.now().isoformat(timespec="seconds")

    if result.get("error") and result["error"] != "rate_limit_429":
        log.error(
            "STATUS=ERROR | emails_found=%d | new_txns=%d | skipped=%d | error=%s",
            result["emails_found"], result["new_transactions"],
            result["skipped"], result["error"],
        )
    else:
        log.info(
            "STATUS=OK | emails_found=%d | new_txns=%d | skipped=%d | error=%s",
            result["emails_found"], result["new_transactions"],
            result["skipped"], result.get("error") or "",
        )
        write_lock({"last_success": now_iso, "last_result": result})


# ─── Scheduler factory ────────────────────────────────────────────────────────

def start_scheduler() -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone="America/Santiago")
    scheduler.add_job(
        scheduled_job,
        CronTrigger(hour=23, minute=30, timezone="America/Santiago"),
        id="gmail_sync_daily",
        name="Gmail sync diario",
        misfire_grace_time=3600,
    )
    scheduler.start()
    log.info("Scheduler iniciado. Próxima ejecución: 23:30 hora Chile (America/Santiago).")
    return scheduler


if __name__ == "__main__":
    import signal

    _scheduler = start_scheduler()
    try:
        signal.pause()
    except (KeyboardInterrupt, SystemExit):
        _scheduler.shutdown()
        log.info("Scheduler detenido.")
