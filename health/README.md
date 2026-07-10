# Panel de salud — Garmin

Módulo independiente del bot de trading que descarga tus métricas de salud
desde **Garmin Connect** (la nube donde sincroniza tu reloj) y genera un panel
HTML autocontenido con:

- **Tarjetas**: pasos del último día, sueño de la última noche, frecuencia
  cardíaca en reposo, Body Battery, estrés promedio y VO₂ máx, con variación
  respecto al promedio del rango.
- **Gráficos** (7 / 30 / 90 días): pasos por día, FC en reposo, sueño por
  etapas (profundo / ligero / REM / despierto) y Body Battery vs. estrés.
- Tooltips al pasar el cursor, navegación por teclado (flechas), modo oscuro
  automático y vista de tabla con todos los valores.

## Requisitos

```bash
pip install -r health/requirements.txt
```

Usa la librería [garminconnect](https://github.com/cyberjunky/python-garminconnect)
(API no oficial de Garmin Connect: no requiere registrarse como desarrollador,
solo tu usuario y contraseña de Garmin).

## Uso con tus datos reales

```bash
export GARMIN_EMAIL="tu-correo@ejemplo.com"
export GARMIN_PASSWORD="tu-contraseña"

python health/garmin_fetch.py --days 90   # descarga los últimos 90 días
python health/build_dashboard.py          # genera health/dashboard.html
```

Abre `health/dashboard.html` en el navegador. La primera vez el login puede
pedir el código MFA por consola; los tokens quedan guardados en
`~/.garminconnect` y las siguientes ejecuciones no piden credenciales.

## Modo demo (sin cuenta Garmin)

```bash
python health/build_dashboard.py --demo
```

Genera 90 días de datos sintéticos realistas para previsualizar el panel.

## Privacidad

`health/data/` (tus métricas descargadas) y `health/dashboard.html` (el panel
con tus datos incrustados) están en `.gitignore`: **los datos de salud nunca se
suben al repositorio**. No escribas tus credenciales en ningún archivo del
repo; usa variables de entorno o un `.env` local (también ignorado).

## Actualización periódica

Para refrescar el panel a diario basta un cron:

```cron
0 7 * * * cd /ruta/a/TradeBot && python health/garmin_fetch.py --days 90 && python health/build_dashboard.py
```
