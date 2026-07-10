"""Genera datos de ejemplo con la misma estructura que garmin_fetch.py,
para previsualizar el panel sin conectarse a Garmin."""

import json
import math
import random
from datetime import date, datetime, timedelta
from pathlib import Path

OUTPUT = Path(__file__).parent / "data" / "health_data.json"


def generate(days: int = 90, seed: int = 7) -> dict:
    rng = random.Random(seed)
    today = date.today()
    entries = []
    for offset in range(days - 1, -1, -1):
        day = today - timedelta(days=offset)
        weekday = day.weekday()
        weekend = weekday >= 5

        base_steps = 6500 if weekend else 9200
        steps = max(1200, int(rng.gauss(base_steps, 2400)))
        # un par de días muy activos por semana
        if rng.random() < 0.18:
            steps += rng.randint(3000, 7000)

        resting_hr = round(52 + 2.5 * math.sin(offset / 9) + rng.gauss(0, 1.4))
        stress = max(8, min(80, round(30 + (8 if not weekend else -4) + rng.gauss(0, 9))))

        total_sleep = max(4.5, min(9.5, rng.gauss(7.6 if weekend else 7.0, 0.7)))
        deep = round(total_sleep * rng.uniform(0.15, 0.22), 2)
        rem = round(total_sleep * rng.uniform(0.20, 0.27), 2)
        awake = round(rng.uniform(0.2, 0.7), 2)
        light = round(total_sleep - deep - rem, 2)

        bb_high = max(40, min(100, round(88 - stress * 0.35 + rng.gauss(0, 6))))
        bb_low = max(3, round(bb_high - rng.uniform(45, 70)))

        entries.append(
            {
                "date": day.isoformat(),
                "steps": steps,
                "resting_hr": resting_hr,
                "stress_avg": stress,
                "body_battery_high": bb_high,
                "body_battery_low": bb_low,
                "calories": int(1900 + steps * 0.04 + rng.gauss(0, 80)),
                "intensity_minutes": max(0, int(steps / 250 + rng.gauss(0, 8))),
                "sleep": {
                    "total_h": round(deep + light + rem, 2),
                    "deep_h": deep,
                    "light_h": light,
                    "rem_h": rem,
                    "awake_h": awake,
                },
            }
        )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "demo",
        "profile": {"name": "Datos de ejemplo", "vo2max": 46.3},
        "days": entries,
    }


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(generate(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Datos de ejemplo guardados en {OUTPUT}")
