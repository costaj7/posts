# -*- coding: utf-8 -*-
"""Testes do pipeline de retreino: regressões do V3 (quantil errado, fairness "any", gate frouxo)."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "infra"))
spec = importlib.util.spec_from_file_location("retreinar_modelo", RAIZ / "scripts" / "retreinar_modelo.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)

PROD = {"roc_auc": 0.7827, "pr_auc": 0.5536, "brier": 0.1350, "recall": 0.5709, "taxa_selecao": 0.2531}
FAIR_OK = {
    "sexo": {"di": 0.81, "eo": 0.002}, "escolaridade": {"di": 0.72, "eo": 0.06},
    "geral": {"min_di": 0.72, "max_eo": 0.06},
}


def candidato(**kw):
    c = dict(PROD)
    c.update(kw)
    return c


class TestThreshold(unittest.TestCase):
    def test_capacidade_25_usa_quantil_075(self):
        """Bug do V3: np.quantile(p, 0.25) selecionava 75% da carteira."""
        p = np.random.default_rng(0).random(10_000)
        thr = rt.threshold_por_capacidade(p, 0.25)
        self.assertAlmostEqual(float((p >= thr).mean()), 0.25, delta=0.01)
        self.assertGreater(thr, np.median(p))


class TestGate(unittest.TestCase):
    def gate(self, cand, fair=FAIR_OK):
        return rt.avaliar_gate_retreino(cand, PROD, fair, FAIR_OK)["resultado"]

    def test_candidato_identico_aprovado(self):
        self.assertEqual(self.gate(candidato()), "APROVADO")

    def test_selecao_de_75_por_cento_reprova(self):
        self.assertEqual(self.gate(candidato(taxa_selecao=0.7559, recall=0.937)), "REPROVADO")

    def test_regressao_de_auc_reprova(self):
        self.assertEqual(self.gate(candidato(roc_auc=0.7700)), "REPROVADO")

    def test_regressao_de_brier_reprova(self):
        self.assertEqual(self.gate(candidato(brier=0.1400)), "REPROVADO")

    def test_recall_alto_nao_compensa_metricas_piores(self):
        self.assertEqual(self.gate(candidato(recall=0.99, roc_auc=0.76)), "REPROVADO")

    def test_fairness_exige_todos_os_atributos(self):
        """Bug do V3: bastava UM atributo passar (any). Agora todos precisam passar."""
        ruim = {"sexo": {"di": 0.95, "eo": 0.01}, "escolaridade": {"di": 0.40, "eo": 0.30},
                "geral": {"min_di": 0.40, "max_eo": 0.30}}
        self.assertEqual(self.gate(candidato(), ruim), "REPROVADO")


class TestFairness(unittest.TestCase):
    def test_classificacao(self):
        self.assertEqual(rt.classificar_fairness(0.85, 0.05), "OK")
        self.assertEqual(rt.classificar_fairness(0.72, 0.15), "ATENCAO")
        self.assertEqual(rt.classificar_fairness(0.60, 0.05), "CRITICO")


if __name__ == "__main__":
    unittest.main(verbosity=2)
