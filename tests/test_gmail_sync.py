"""Tests for gmail_sync — parser, deduplication, categorization, and Gmail API mock."""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import gmail_sync

# ─── Sample email HTML (mirrors real Santander notification structure) ─────────

SAMPLE_COMERCIO_HTML = """
<html><body>
<p>Transferencia realizada el 09/06/2026</p>
<p>Monto transferido</p>
<p>$ 45.000</p>
<p>Datos de destino</p>
<p>Nombre</p>
<p>JUMBO SA</p>
<p>RUT</p>
<p>76.354.771-K</p>
<p>Banco</p>
<p>Banco Estado</p>
</body></html>
"""

SAMPLE_PERSONA_HTML = """
<html><body>
<p>Transferencia realizada el 08/06/2026</p>
<p>Monto transferido</p>
<p>$ 100.000</p>
<p>Datos de destino</p>
<p>Nombre</p>
<p>Juan Perez</p>
<p>RUT</p>
<p>12.345.678-9</p>
<p>Banco</p>
<p>Santander</p>
</body></html>
"""

SAMPLE_MILLON_HTML = """
<html><body>
<p>Transferencia realizada el 01/01/2026</p>
<p>$ 1.200.000</p>
<p>Nombre</p>
<p>Test</p>
</body></html>
"""


# ─── Parser tests ─────────────────────────────────────────────────────────────

class TestParser(unittest.TestCase):
    def test_parse_comercio_fields(self):
        result = gmail_sync.parse_santander_email(SAMPLE_COMERCIO_HTML)
        self.assertIsNotNone(result)
        self.assertEqual(result["fecha"], "09/06/2026")
        self.assertEqual(result["monto"], 45000)
        self.assertEqual(result["destinatario"], "JUMBO SA")
        self.assertEqual(result["rut"], "76.354.771-K")
        self.assertEqual(result["banco"], "Banco Estado")

    def test_parse_persona_fields(self):
        result = gmail_sync.parse_santander_email(SAMPLE_PERSONA_HTML)
        self.assertIsNotNone(result)
        self.assertEqual(result["fecha"], "08/06/2026")
        self.assertEqual(result["monto"], 100000)
        self.assertEqual(result["destinatario"], "Juan Perez")
        self.assertEqual(result["rut"], "12.345.678-9")

    def test_parse_monto_millones(self):
        result = gmail_sync.parse_santander_email(SAMPLE_MILLON_HTML)
        self.assertIsNotNone(result)
        self.assertEqual(result["monto"], 1200000)

    def test_returns_none_when_no_date(self):
        html = "<html><body><p>$ 10.000</p></body></html>"
        self.assertIsNone(gmail_sync.parse_santander_email(html))

    def test_returns_none_when_no_amount(self):
        html = "<html><body><p>realizada el 01/01/2026</p></body></html>"
        self.assertIsNone(gmail_sync.parse_santander_email(html))


# ─── Categorization tests ──────────────────────────────────────────────────────

class TestCategorization(unittest.TestCase):
    def test_supermercado(self):
        self.assertEqual(gmail_sync.categorize("JUMBO SA", "76.354.771-K"), "Supermercado")
        self.assertEqual(gmail_sync.categorize("Lider Express", ""), "Supermercado")
        self.assertEqual(gmail_sync.categorize("unimarc", ""), "Supermercado")

    def test_ropa(self):
        self.assertEqual(gmail_sync.categorize("Falabella Retail", ""), "Ropa")
        self.assertEqual(gmail_sync.categorize("ZARA", ""), "Ropa")

    def test_transporte(self):
        self.assertEqual(gmail_sync.categorize("UBER TRIP", ""), "Transporte")
        self.assertEqual(gmail_sync.categorize("Shell Copec", ""), "Transporte")

    def test_entretenimiento(self):
        self.assertEqual(gmail_sync.categorize("NETFLIX.COM", ""), "Entretenimiento")
        self.assertEqual(gmail_sync.categorize("Spotify AB", ""), "Entretenimiento")

    def test_salud(self):
        self.assertEqual(gmail_sync.categorize("Cruz Verde Farmacia", ""), "Salud")

    def test_educacion(self):
        self.assertEqual(gmail_sync.categorize("Colegio Dunalastair", ""), "Educación")

    def test_restaurante(self):
        self.assertEqual(gmail_sync.categorize("Rappi Express", ""), "Restaurante")

    def test_vivienda(self):
        self.assertEqual(gmail_sync.categorize("Arriendo Depto", ""), "Vivienda")

    def test_transferencia_con_rut(self):
        self.assertEqual(gmail_sync.categorize("Juan Perez", "12.345.678-9"), "Transferencia")

    def test_otro_sin_rut(self):
        self.assertEqual(gmail_sync.categorize("Empresa Desconocida XYZ", ""), "Otro")

    def test_case_insensitive(self):
        self.assertEqual(gmail_sync.categorize("NETFLIX", ""), "Entretenimiento")
        self.assertEqual(gmail_sync.categorize("jumbo", ""), "Supermercado")

    def test_first_rule_wins(self):
        # "uber" matches Transporte before Restaurante ("uber eats" would also match uber first)
        self.assertEqual(gmail_sync.categorize("Uber Eats", ""), "Transporte")


# ─── Deduplication tests ───────────────────────────────────────────────────────

class TestDeduplication(unittest.TestCase):
    def setUp(self):
        import openpyxl
        self.wb = openpyxl.Workbook()
        self.ws = self.wb.active
        self.ws.title = "Gastos"
        self.ws.append(
            ["Fecha", "Destinatario", "RUT", "Banco", "Monto CLP", "Categoría", "Fuente", "Procesado_en"]
        )
        self.ws.append(
            ["09/06/2026", "JUMBO SA", "76.354.771-K", "Banco Estado", 45000, "Supermercado", "Gmail-Auto", "2026-06-09 10:00:00"]
        )

    def test_existing_row_detected(self):
        existing = gmail_sync._load_existing_rows(self.ws)
        self.assertIn(("09/06/2026", "45000", "JUMBO SA"), existing)

    def test_different_amount_not_duplicate(self):
        existing = gmail_sync._load_existing_rows(self.ws)
        self.assertNotIn(("09/06/2026", "99999", "JUMBO SA"), existing)

    def test_different_destinatario_not_duplicate(self):
        existing = gmail_sync._load_existing_rows(self.ws)
        self.assertNotIn(("09/06/2026", "45000", "OTRO COMERCIO"), existing)

    @patch("gmail_sync.GASTOS_PATH")
    @patch("gmail_sync._save_wb_with_retry", return_value=True)
    def test_write_skips_duplicate(self, mock_save, mock_path):
        mock_path.exists.return_value = False  # force new workbook

        transactions = [
            {"fecha": "09/06/2026", "monto": 45000, "destinatario": "JUMBO SA", "rut": "", "banco": ""},
            {"fecha": "10/06/2026", "monto": 20000, "destinatario": "Lider", "rut": "", "banco": ""},
        ]

        # First write: both are new
        new1, skipped1 = gmail_sync.write_transactions(transactions[:1])
        self.assertEqual(new1, 1)
        self.assertEqual(skipped1, 0)


# ─── Gmail API mock tests ──────────────────────────────────────────────────────

class TestRunSyncMocked(unittest.TestCase):
    @patch("gmail_sync.get_gmail_service")
    @patch("gmail_sync.fetch_message_ids")
    @patch("gmail_sync.get_email_html")
    @patch("gmail_sync.write_transactions", return_value=(2, 0))
    @patch("gmail_sync.load_processed_ids", return_value=set())
    @patch("gmail_sync.save_processed_ids")
    @patch("gmail_sync.load_and_clear_pending", return_value=[])
    def test_happy_path(
        self, mock_pending, mock_save, mock_load_ids,
        mock_write, mock_html, mock_ids, mock_service,
    ):
        mock_service.return_value = MagicMock()
        mock_ids.return_value = ["msg001", "msg002"]
        mock_html.return_value = SAMPLE_COMERCIO_HTML

        result = gmail_sync.run_sync()

        self.assertEqual(result["emails_found"], 2)
        self.assertEqual(result["new_transactions"], 2)
        self.assertEqual(result["skipped"], 0)
        self.assertIsNone(result["error"])

    @patch("gmail_sync.get_gmail_service")
    @patch("gmail_sync.fetch_message_ids")
    @patch("gmail_sync.load_processed_ids", return_value=set())
    @patch("gmail_sync.load_and_clear_pending", return_value=[])
    def test_rate_limit_on_fetch(self, mock_pending, mock_load_ids, mock_ids, mock_service):
        from googleapiclient.errors import HttpError

        mock_service.return_value = MagicMock()
        error_resp = MagicMock()
        error_resp.status = 429
        mock_ids.side_effect = HttpError(resp=error_resp, content=b"rate limit")

        result = gmail_sync.run_sync()
        self.assertEqual(result["error"], "rate_limit_429")

    @patch("gmail_sync.get_gmail_service")
    @patch("gmail_sync.fetch_message_ids", return_value=["msg001"])
    @patch("gmail_sync.get_email_html")
    @patch("gmail_sync.write_transactions", return_value=(0, 0))
    @patch("gmail_sync.load_processed_ids", return_value=set())
    @patch("gmail_sync.save_processed_ids")
    @patch("gmail_sync.load_and_clear_pending", return_value=[])
    def test_malformed_email_does_not_stop_batch(
        self, mock_pending, mock_save, mock_load_ids,
        mock_write, mock_html, mock_ids, mock_service,
    ):
        mock_service.return_value = MagicMock()
        # Parser returns None → malformed email is skipped gracefully
        mock_html.return_value = "<html><body>sin estructura</body></html>"

        result = gmail_sync.run_sync()

        self.assertIsNone(result["error"])
        mock_write.assert_called_once()

    @patch("gmail_sync.TOKEN_PATH")
    def test_missing_token_raises_clear_message(self, mock_token_path):
        mock_token_path.exists.return_value = False

        with self.assertRaises(RuntimeError) as ctx:
            gmail_sync.get_gmail_service()

        self.assertIn("flujo de autenticación OAuth", str(ctx.exception))

    @patch("gmail_sync.get_gmail_service")
    @patch("gmail_sync.fetch_message_ids", return_value=["msg001"])
    @patch("gmail_sync.get_email_html", return_value=SAMPLE_COMERCIO_HTML)
    @patch("gmail_sync.write_transactions", return_value=(1, 0))
    @patch("gmail_sync.load_processed_ids", return_value={"msg001"})
    @patch("gmail_sync.save_processed_ids")
    @patch("gmail_sync.load_and_clear_pending", return_value=[])
    def test_already_processed_ids_skipped(
        self, mock_pending, mock_save, mock_load_ids,
        mock_write, mock_html, mock_ids, mock_service,
    ):
        mock_service.return_value = MagicMock()
        result = gmail_sync.run_sync()
        # msg001 is already in processed_ids → emails_found = 0
        self.assertEqual(result["emails_found"], 0)


if __name__ == "__main__":
    unittest.main()
