# -*- coding: utf-8 -*-
"""
Transformações de features compartilhadas entre treino e serving.

Por que este módulo existe
--------------------------
Se a função de feature engineering for definida dentro do notebook (__main__),
o joblib grava a referência `__main__.criar_features` e a API não consegue
desserializar o artefato. Colocar a função em um módulo versionado garante que
treino, batch e serving usem exatamente a mesma implementação (evita
training-serving skew e torna o artefato portátil).
"""

from __future__ import annotations

import pandas as pd

# Atributos usados apenas em auditoria de fairness; nunca entram no modelo.
COLS_PROTEGIDAS = ["sexo", "escolaridade", "estado_civil", "idade"]

COLS_ATRASO = ["atraso_0", "atraso_2", "atraso_3", "atraso_4", "atraso_5", "atraso_6"]
COLS_PAGAMENTO = [f"pagamento_{i}" for i in range(1, 7)]
COLS_FATURA = [f"fatura_{i}" for i in range(1, 7)]

COLS_DERIVADAS = [
    "utilizacao_limite",
    "atraso_maximo",
    "qtd_atrasos",
    "pagamento_total",
    "fatura_total",
    "ratio_pagamento_fatura",
]


def criar_features(X: pd.DataFrame) -> pd.DataFrame:
    """Cria features de comportamento de crédito e remove atributos protegidos.

    A função é usada DENTRO do pipeline. Assim, treino e serving aplicam
    exatamente a mesma transformação, evitando training-serving skew.
    """
    X = X.copy()
    X = X.drop(columns=[c for c in COLS_PROTEGIDAS if c in X.columns])
    eps = 1.0  # evita divisão por zero sem distorcer a escala

    X["utilizacao_limite"] = (X["fatura_1"] / (X["limite_credito"] + eps)).clip(-10, 10)
    X["atraso_maximo"] = X[COLS_ATRASO].max(axis=1)
    X["qtd_atrasos"] = (X[COLS_ATRASO] > 0).sum(axis=1)
    X["pagamento_total"] = X[COLS_PAGAMENTO].sum(axis=1)
    X["fatura_total"] = X[COLS_FATURA].sum(axis=1)
    X["ratio_pagamento_fatura"] = (
        X["pagamento_total"] / (X["fatura_total"].abs() + eps)
    ).clip(-10, 10)
    return X
