# -*- coding: utf-8 -*-
"""
preparar_base.py
================
Script de ingestão (camada DataOps) do trabalho de MLOps.

Objetivo
--------
Baixar a base pública "Default of Credit Card Clients" (UCI Machine Learning
Repository, ID 350), aplicar limpeza/normalização mínima e gravar a base
analítica em CSV, além do dicionário de dados e do manifesto de linhagem.

A base original tem 30.000 clientes de cartão de crédito em Taiwan (2005) e
o alvo indica inadimplência no mês seguinte. Ela é usada aqui apenas com fins
acadêmicos; o contexto de negócio é fictício (CrediFlow Pay).

Execução:
    python scripts/preparar_base.py

Saídas:
    bases/raw/default_of_credit_card_clients.zip
    bases/credit_default_uci.csv
    bases/dicionario_dados.csv
    bases/manifesto_base.json
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# 1. Caminhos e constantes
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[1]
BASES = RAIZ / "bases"
RAW = BASES / "raw"
BASES.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)

URL_UCI = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)
ARQ_ZIP = RAW / "default_of_credit_card_clients.zip"
ARQ_CSV = BASES / "credit_default_uci.csv"
ARQ_DIC = BASES / "dicionario_dados.csv"
ARQ_MANIFESTO = BASES / "manifesto_base.json"

SEED = 42

# Mapeamento de nomes originais -> nomes analíticos (snake_case em português)
MAPA_COLUNAS = {
    "ID": "id_cliente",
    "LIMIT_BAL": "limite_credito",
    "SEX": "sexo",
    "EDUCATION": "escolaridade",
    "MARRIAGE": "estado_civil",
    "AGE": "idade",
    "PAY_0": "atraso_0",
    "PAY_2": "atraso_2",
    "PAY_3": "atraso_3",
    "PAY_4": "atraso_4",
    "PAY_5": "atraso_5",
    "PAY_6": "atraso_6",
    "BILL_AMT1": "fatura_1",
    "BILL_AMT2": "fatura_2",
    "BILL_AMT3": "fatura_3",
    "BILL_AMT4": "fatura_4",
    "BILL_AMT5": "fatura_5",
    "BILL_AMT6": "fatura_6",
    "PAY_AMT1": "pagamento_1",
    "PAY_AMT2": "pagamento_2",
    "PAY_AMT3": "pagamento_3",
    "PAY_AMT4": "pagamento_4",
    "PAY_AMT5": "pagamento_5",
    "PAY_AMT6": "pagamento_6",
    "default payment next month": "inadimplente",
}


def sha256_arquivo(caminho: Path) -> str:
    """Calcula o hash SHA-256 de um arquivo (versionamento imutável)."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 2. Download idempotente (só baixa se ainda não existir)
# ---------------------------------------------------------------------------
if not ARQ_ZIP.exists():
    print("[DataOps] Baixando base pública da UCI...")
    resposta = requests.get(URL_UCI, timeout=120)
    resposta.raise_for_status()
    ARQ_ZIP.write_bytes(resposta.content)
    print(f"[DataOps] Download concluído: {ARQ_ZIP.name} "
          f"({ARQ_ZIP.stat().st_size / 1_048_576:.2f} MB)")
else:
    print(f"[DataOps] Base bruta já existe, reaproveitando: {ARQ_ZIP.name}")

# ---------------------------------------------------------------------------
# 3. Extração e leitura (a planilha original tem 1 linha de título)
# ---------------------------------------------------------------------------
with zipfile.ZipFile(ARQ_ZIP) as z:
    nome_xls = next(n for n in z.namelist() if n.lower().endswith(".xls"))
    bruto = pd.read_excel(io.BytesIO(z.read(nome_xls)), header=1)

print(f"[DataOps] Base bruta: {bruto.shape[0]:,} linhas x {bruto.shape[1]} colunas")

# ---------------------------------------------------------------------------
# 4. Limpeza e padronização
# ---------------------------------------------------------------------------
df = bruto.rename(columns=MAPA_COLUNAS).copy()

# O ID é apenas um identificador sequencial; removemos para evitar que o
# modelo aprenda ruído e para reduzir exposição de dados (minimização/LGPD).
df = df.drop(columns=["id_cliente"])

# Duplicatas exatas (mesmo perfil, sem o ID) são removidas para evitar que o
# mesmo registro apareça em treino e teste (vazamento) e para reduzir ruído.
qtd_duplicatas = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print(f"[DataOps] Duplicatas exatas removidas: {qtd_duplicatas}")

# Categorias originais -> rótulos legíveis
df["sexo"] = df["sexo"].map({1: "Masculino", 2: "Feminino"})
df["escolaridade"] = df["escolaridade"].map({
    1: "Pós-graduação",
    2: "Universidade",
    3: "Ensino médio",
    4: "Outros",
    0: "Outros", 5: "Outros", 6: "Outros",
})
df["estado_civil"] = df["estado_civil"].map({
    1: "Casado",
    2: "Solteiro",
    3: "Outros",
    0: "Outros",
})

# Garantia de tipos e de alvo binário
df["inadimplente"] = df["inadimplente"].astype("int8")
colunas_numericas = [c for c in df.columns if c not in
                     ["sexo", "escolaridade", "estado_civil", "inadimplente"]]
df[colunas_numericas] = df[colunas_numericas].astype("int64")

# Verificações mínimas de qualidade (o notebook aprofunda com contrato)
assert df["inadimplente"].isin([0, 1]).all(), "Alvo fora do domínio {0,1}"
assert df[["sexo", "escolaridade", "estado_civil"]].notna().all().all(), \
    "Categoria não mapeada encontrada"
assert not df.duplicated().any(), "Existem linhas duplicadas"
assert (df["idade"] > 0).all(), "Idade inválida"

# ---------------------------------------------------------------------------
# 5. Persistência da base analítica
# ---------------------------------------------------------------------------
df.to_csv(ARQ_CSV, index=False, encoding="utf-8", lineterminator="\n")
print(f"[DataOps] Base analítica salva: {ARQ_CSV.name} ({df.shape[0]:,} x {df.shape[1]})")
print(f"[DataOps] Taxa de inadimplência: {df['inadimplente'].mean():.2%}")

# ---------------------------------------------------------------------------
# 6. Dicionário de dados (contrato semântico)
# ---------------------------------------------------------------------------
dicionario = [
    ("limite_credito", "numérica", "Limite total de crédito concedido (NT$)", ">= 0", "feature"),
    ("sexo", "categórica", "Sexo declarado do cliente (uso apenas em auditoria de fairness)", "Masculino/Feminino", "sensivel_monitoramento"),
    ("escolaridade", "categórica", "Escolaridade declarada (uso apenas em auditoria de fairness)", "Pós-graduação/Universidade/Ensino médio/Outros", "sensivel_monitoramento"),
    ("estado_civil", "categórica", "Estado civil declarado (uso apenas em auditoria de fairness)", "Casado/Solteiro/Outros", "sensivel_monitoramento"),
    ("idade", "numérica", "Idade em anos (uso apenas em auditoria de fairness)", "21 a 79", "sensivel_monitoramento"),
    ("atraso_0", "numérica", "Situação do pagamento em set/2005 (-2=sem consumo, -1=pago, 0=rotativo, 1-9=meses de atraso)", "-2 a 9", "feature"),
    ("atraso_2", "numérica", "Situação do pagamento em ago/2005", "-2 a 9", "feature"),
    ("atraso_3", "numérica", "Situação do pagamento em jul/2005", "-2 a 9", "feature"),
    ("atraso_4", "numérica", "Situação do pagamento em jun/2005", "-2 a 9", "feature"),
    ("atraso_5", "numérica", "Situação do pagamento em mai/2005", "-2 a 9", "feature"),
    ("atraso_6", "numérica", "Situação do pagamento em abr/2005", "-2 a 9", "feature"),
    ("fatura_1", "numérica", "Valor da fatura em set/2005 (NT$)", "livre", "feature"),
    ("fatura_2", "numérica", "Valor da fatura em ago/2005 (NT$)", "livre", "feature"),
    ("fatura_3", "numérica", "Valor da fatura em jul/2005 (NT$)", "livre", "feature"),
    ("fatura_4", "numérica", "Valor da fatura em jun/2005 (NT$)", "livre", "feature"),
    ("fatura_5", "numérica", "Valor da fatura em mai/2005 (NT$)", "livre", "feature"),
    ("fatura_6", "numérica", "Valor da fatura em abr/2005 (NT$)", "livre", "feature"),
    ("pagamento_1", "numérica", "Valor pago em set/2005 (NT$)", ">= 0", "feature"),
    ("pagamento_2", "numérica", "Valor pago em ago/2005 (NT$)", ">= 0", "feature"),
    ("pagamento_3", "numérica", "Valor pago em jul/2005 (NT$)", ">= 0", "feature"),
    ("pagamento_4", "numérica", "Valor pago em jun/2005 (NT$)", ">= 0", "feature"),
    ("pagamento_5", "numérica", "Valor pago em mai/2005 (NT$)", ">= 0", "feature"),
    ("pagamento_6", "numérica", "Valor pago em abr/2005 (NT$)", ">= 0", "feature"),
    ("inadimplente", "numérica", "Alvo: 1 = inadimplente no mês seguinte; 0 = adimplente", "0/1", "target"),
]
pd.DataFrame(dicionario, columns=["coluna", "tipo", "descricao", "dominio", "papel"]) \
    .to_csv(ARQ_DIC, index=False, encoding="utf-8", lineterminator="\n")
print(f"[DataOps] Dicionário de dados salvo: {ARQ_DIC.name}")

# ---------------------------------------------------------------------------
# 7. Manifesto de linhagem/versionamento
# ---------------------------------------------------------------------------
manifesto = {
    "dataset_id": "uci-credit-default",
    "versao": "1.0.0",
    "fonte": URL_UCI,
    "origem": "UCI Machine Learning Repository - Default of Credit Card Clients (ID 350)",
    "licenca": "Uso acadêmico; consulte os termos da UCI",
    "data_processamento_utc": datetime.now(timezone.utc).isoformat(),
    "linhas": int(df.shape[0]),
    "colunas": int(df.shape[1]),
    "taxa_inadimplencia": round(float(df["inadimplente"].mean()), 6),
    "hash_sha256_csv": sha256_arquivo(ARQ_CSV),
    "hash_sha256_zip": sha256_arquivo(ARQ_ZIP),
    "seed": SEED,
    "observacoes": [
        "ID removido por minimização de dados.",
        f"{qtd_duplicatas} duplicatas exatas removidas para evitar vazamento treino/teste.",
        "Categorias 0/5/6 de escolaridade e 0 de estado civil agrupadas em 'Outros'.",
        "Base histórica de 2005; uso acadêmico, não produção real.",
    ],
}
ARQ_MANIFESTO.write_text(
    json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"[DataOps] Manifesto de linhagem salvo: {ARQ_MANIFESTO.name}")
print(f"[DataOps] SHA-256 da base: {manifesto['hash_sha256_csv'][:16]}...")
