# -*- coding: utf-8 -*-
"""
test_features.py
================
Testes de unidade para a função de feature engineering (infra/app/features.py).

Garante consistência entre treino e serving (evita training-serving skew).
Executar com: python -m unittest tests/test_features.py -v
"""

import sys, unittest
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra" / "app"))
from features import criar_features, COLS_PROTEGIDAS, COLS_DERIVADAS


class TestFeatureEngineering(unittest.TestCase):
    """Testes para verificar corretude das transformações de features."""

    def setUp(self):
        """Cria um DataFrame sintético para teste."""
        self.df = pd.DataFrame({
            "limite_credito": [10000, 50000, 20000, 0],
            "sexo": ["Masculino", "Feminino", "Feminino", "Masculino"],
            "escolaridade": ["Universidade", "Ensino médio", "Pós-graduação", "Outros"],
            "estado_civil": ["Solteiro", "Casado", "Solteiro", "Casado"],
            "idade": [25, 40, 35, 60],
            "atraso_0": [0, 2, -1, 1],
            "atraso_2": [0, 1, 0, 3],
            "atraso_3": [0, 0, 0, 2],
            "atraso_4": [0, 0, 0, 1],
            "atraso_5": [0, 0, 0, 0],
            "atraso_6": [0, 0, 0, 0],
            "fatura_1": [2000, 15000, 8000, 0],
            "fatura_2": [1800, 14000, 7000, 0],
            "fatura_3": [1700, 13000, 6000, 0],
            "fatura_4": [1600, 12000, 5000, 0],
            "fatura_5": [1500, 11000, 4000, 0],
            "fatura_6": [1400, 10000, 3000, 0],
            "pagamento_1": [1000, 5000, 3000, 0],
            "pagamento_2": [1000, 4500, 2800, 0],
            "pagamento_3": [800, 4000, 2500, 0],
            "pagamento_4": [800, 3500, 2200, 0],
            "pagamento_5": [700, 3000, 2000, 0],
            "pagamento_6": [700, 2800, 1800, 0],
        })

    def test_atributos_protegidos_removidos(self):
        """Atributos protegidos nunca devem entrar no modelo."""
        resultado = criar_features(self.df.copy())
        for coluna in COLS_PROTEGIDAS:
            self.assertNotIn(coluna, resultado.columns, f"{coluna} não deveria estar nas features")

    def test_features_derivadas_criadas(self):
        """Todas as features derivadas devem estar presentes no resultado."""
        resultado = criar_features(self.df.copy())
        for coluna in COLS_DERIVADAS:
            self.assertIn(coluna, resultado.columns, f"{coluna} deveria ser criada")

    def test_sem_valores_nulos(self):
        """O resultado não deve conter valores nulos."""
        resultado = criar_features(self.df.copy())
        self.assertFalse(resultado.isna().any().any(), "Não deve haver nulos nas features")

    def test_utilizacao_limite_limite_zero(self):
        """Com limite_credito = 0, utilizacao_limite não deve explodir."""
        resultado = criar_features(self.df.copy())
        linha_zero = resultado.iloc[3]  # limite_credito = 0
        self.assertTrue(np.isfinite(linha_zero["utilizacao_limite"]), "utilizacao_limite deve ser finita com limite zero")

    def test_ratio_pagamento_fatura_fatura_zero(self):
        """Com fatura_total = 0, ratio não deve explodir."""
        resultado = criar_features(self.df.copy())
        linha_zero = resultado.iloc[3]  # faturas todas zero
        self.assertTrue(np.isfinite(linha_zero["ratio_pagamento_fatura"]), "ratio deve ser finita com fatura zero")

    def test_deterministico(self):
        """A mesma entrada deve produzir a mesma saída."""
        r1 = criar_features(self.df.copy())
        r2 = criar_features(self.df.copy())
        pd.testing.assert_frame_equal(r1, r2, "Feature engineering deve ser determinístico")

    def test_nao_modifica_dataframe_original(self):
        """A função não deve modificar o DataFrame de entrada."""
        df_original = self.df.copy()
        criar_features(self.df)
        pd.testing.assert_frame_equal(self.df, df_original, "DataFrame original não deve ser modificado")

    def test_colunas_esperadas(self):
        """Verifica que colunas esperadas estão presentes e ausentes."""
        resultado = criar_features(self.df.copy())
        colunas_esperadas = [
            "limite_credito", "atraso_0", "atraso_2", "atraso_3",
            "atraso_4", "atraso_5", "atraso_6", "fatura_1", "fatura_2",
            "fatura_3", "fatura_4", "fatura_5", "fatura_6",
            "pagamento_1", "pagamento_2", "pagamento_3", "pagamento_4",
            "pagamento_5", "pagamento_6",
        ] + COLS_DERIVADAS
        for coluna in colunas_esperadas:
            self.assertIn(coluna, resultado.columns, f"{coluna} deveria estar presente")


if __name__ == "__main__":
    unittest.main()