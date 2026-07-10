"""Descarga métricas de salud desde Garmin Connect.

Uso:
    export GARMIN_EMAIL="tu-correo@ejemplo.com"
    export GARMIN_PASSWORD="tu-contraseña"
    python health/garmin_fetch.py --days 90

La primera vez pide el código MFA si tu cuenta lo tiene activado; después
reutiliza los tokens guardados en ~/.garminconnect y no vuelve a pedir la
contraseña. Escribe health/data/health_data.json (ignorado por git: son
datos personales).
"""

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

try:
    from garminconnect import Garmin
except ImportError:
    sys.exit(
        "Falta la librería garminconnect. Instálala con:\n"
        "  pip install -r health/requirements.txt"
    )

TOKEN_STORE = os.path.expanduser("~/.garminconnect")
OUTPUT = Path(__file__).parent / "data" / "health_data.json"


def login() -> Garmin:
    """Inicia sesión reutilizando tokens guardados; si no existen, usa
    GARMIN_EMAIL / GARMIN_PASSWORD (con soporte MFA) y los guarda."""
    try:
        api = Garmin()
        api.login(TOKEN_STORE)
        return api
    except Exception:
        pass

    email = os.environ.get("GARMIN_EMAIL")
    password = os.environ.get("GARMIN_PASSWORD")
    if not email or not password:
        sys.exit(
            "No hay tokens guardados y faltan credenciales.\n"
            "Define las variables de entorno GARMIN_EMAIL y GARMIN_PASSWORD."
        )

    api = Garmin(email=email, password=password, prompt_mfa=lambda: input("Código MFA: "))
    api.login()
    api.garth.dump(TOKEN_STORE)
    print(f"Sesión iniciada; tokens guardados en {TOKEN_STORE}")
    return api


def seconds_to_hours(value) -> float:
    return round((value or 0) / 3600, 2)


def fetch_day(api: Garmin, day: date) -> dict:
    iso = day.isoformat()
    entry = {"date": iso}

    try:
        summary = api.get_user_summary(iso) or {}
    except Exception as exc:
        print(f"  {iso}: sin resumen diario ({exc})")
        summary = {}

    entry["steps"] = summary.get("totalSteps")
    entry["resting_hr"] = summary.get("restingHeartRate")
    entry["stress_avg"] = summary.get("averageStressLevel")
    entry["body_battery_high"] = summary.get("bodyBatteryHighestValue")
    entry["body_battery_low"] = summary.get("bodyBatteryLowestValue")
    entry["calories"] = summary.get("totalKilocalories")
    entry["intensity_minutes"] = (summary.get("moderateIntensityMinutes") or 0) + 2 * (
        summary.get("vigorousIntensityMinutes") or 0
    )

    try:
        sleep = (api.get_sleep_data(iso) or {}).get("dailySleepDTO") or {}
        entry["sleep"] = {
            "total_h": seconds_to_hours(sleep.get("sleepTimeSeconds")),
            "deep_h": seconds_to_hours(sleep.get("deepSleepSeconds")),
            "light_h": seconds_to_hours(sleep.get("lightSleepSeconds")),
            "rem_h": seconds_to_hours(sleep.get("remSleepSeconds")),
            "awake_h": seconds_to_hours(sleep.get("awakeSleepSeconds")),
        }
    except Exception as exc:
        print(f"  {iso}: sin datos de sueño ({exc})")
        entry["sleep"] = None

    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=90, help="días hacia atrás (por defecto 90)")
    args = parser.parse_args()

    api = login()

    profile = {"name": None, "vo2max": None}
    try:
        profile["name"] = api.get_full_name()
    except Exception:
        pass
    try:
        metrics = api.get_max_metrics(date.today().isoformat())
        if metrics:
            generic = (metrics[0].get("generic") or {}) if isinstance(metrics, list) else {}
            profile["vo2max"] = generic.get("vo2MaxPreciseValue") or generic.get("vo2MaxValue")
    except Exception:
        pass

    today = date.today()
    days = []
    print(f"Descargando {args.days} días de datos de Garmin Connect...")
    for offset in range(args.days - 1, -1, -1):
        day = today - timedelta(days=offset)
        days.append(fetch_day(api, day))
        print(f"  {day.isoformat()} listo")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "garmin",
        "profile": profile,
        "days": days,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Datos guardados en {OUTPUT}")
    print("Ahora genera el panel con: python health/build_dashboard.py")


if __name__ == "__main__":
    main()
