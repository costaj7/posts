# -*- coding: utf-8 -*-
"""Testes de contrato e smoke test da API (executar após gerar os artefatos)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "infra"))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

CLIENTE = {
    "limite_credito": 50000,
    "idade": 35,
    "sexo": "Feminino",
    "escolaridade": "Universidade",
    "estado_civil": "Solteiro",
    "atraso_0": 0,
    "atraso_2": 0,
    "atraso_3": 0,
    "atraso_4": 0,
    "atraso_5": 0,
    "atraso_6": 0,
    "fatura_1": 20000,
    "fatura_2": 18000,
    "fatura_3": 17000,
    "fatura_4": 16000,
    "fatura_5": 15000,
    "fatura_6": 14000,
    "pagamento_1": 2000,
    "pagamento_2": 1800,
    "pagamento_3": 1500,
    "pagamento_4": 1500,
    "pagamento_5": 1000,
    "pagamento_6": 1000,
}


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_model_info_tem_versao(self) -> None:
        r = self.client.get("/model-info")
        self.assertEqual(r.status_code, 200)
        self.assertIn("versao", r.json())
        self.assertTrue(r.json()["uso_previsto"])

    def test_predict_contrato(self) -> None:
        r = self.client.post("/predict", json=CLIENTE)
        self.assertEqual(r.status_code, 200)
        corpo = r.json()
        self.assertGreaterEqual(corpo["probabilidade_inadimplencia"], 0.0)
        self.assertLessEqual(corpo["probabilidade_inadimplencia"], 1.0)
        self.assertIn(corpo["decisao"], {"fluxo_normal", "revisao_manual"})
        self.assertEqual(corpo["versao_modelo"], "1.0.0")
        self.assertIn("X-Inference-Ms", r.headers)

    def test_payload_invalido_retorna_422(self) -> None:
        invalido = dict(CLIENTE)
        invalido["idade"] = 5
        r = self.client.post("/predict", json=invalido)
        self.assertEqual(r.status_code, 422)

    def test_metrics_prometheus(self) -> None:
        self.client.post("/predict", json=CLIENTE)
        r = self.client.get("/metrics")
        self.assertEqual(r.status_code, 200)
        self.assertIn("model_requests_total", r.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
