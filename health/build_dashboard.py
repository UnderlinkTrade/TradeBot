"""Genera health/dashboard.html a partir de health/data/health_data.json.

Uso:
    python health/build_dashboard.py           # usa los datos descargados de Garmin
    python health/build_dashboard.py --demo    # genera y usa datos de ejemplo

Luego abre health/dashboard.html en el navegador.
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
DATA_FILE = HERE / "data" / "health_data.json"
TEMPLATE = HERE / "template.html"
OUTPUT = HERE / "dashboard.html"
PLACEHOLDER = "/*__DATA__*/null"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="generar datos de ejemplo antes de construir")
    args = parser.parse_args()

    if args.demo:
        from demo_data import generate

        DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        DATA_FILE.write_text(json.dumps(generate(), ensure_ascii=False, indent=1), encoding="utf-8")
        print("Datos de ejemplo generados.")

    if not DATA_FILE.exists():
        raise SystemExit(
            f"No existe {DATA_FILE}.\n"
            "Descarga tus datos con: python health/garmin_fetch.py\n"
            "o prueba el modo demo:   python health/build_dashboard.py --demo"
        )

    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    template = TEMPLATE.read_text(encoding="utf-8")
    if PLACEHOLDER not in template:
        raise SystemExit(f"La plantilla {TEMPLATE} no contiene el marcador {PLACEHOLDER}")

    html = template.replace(PLACEHOLDER, json.dumps(data, ensure_ascii=False))
    OUTPUT.write_text("<!doctype html>\n<meta charset='utf-8'>\n" + html, encoding="utf-8")
    print(f"Panel generado: {OUTPUT}")
    print("Ábrelo en tu navegador para verlo.")


if __name__ == "__main__":
    main()
