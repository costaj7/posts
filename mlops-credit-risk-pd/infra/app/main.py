# -*- coding: utf-8 -*-
"""
API de serving do modelo CrediFlow PD (FastAPI).

Esta camada é deliberadamente "fina": ela não treina nem transforma regras de
negócio. Apenas carrega o pipeline versionado (artefato imutável), aplica o
threshold aprovado e devolve a probabilidade + decisão. Toda a lógica de
features vive dentro do pipeline scikit-learn, garantindo consistência entre
treino e serving (evita training-serving skew).

Variáveis de ambiente:
    MODEL_PATH     caminho do pipeline .joblib (default: artefatos/modelo_pd.joblib)
    IDENTITY_PATH  caminho do model_identity.json
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request, Response
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. Carga do artefato e da identidade do modelo
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.getenv("MODEL_PATH", RAIZ / "artefatos" / "modelo_pd.joblib"))
IDENTITY_PATH = Path(
    os.getenv("IDENTITY_PATH", RAIZ / "artefatos" / "model_identity.json")
)

if not MODEL_PATH.exists():
    raise RuntimeError(f"Artefato do modelo não encontrado: {MODEL_PATH}")
if not IDENTITY_PATH.exists():
    raise RuntimeError(f"Identidade do modelo não encontrada: {IDENTITY_PATH}")

MODELO = joblib.load(MODEL_PATH)
IDENTIDADE = json.loads(IDENTITY_PATH.read_text(encoding="utf-8"))
THRESHOLD = float(IDENTIDADE["desempenho"]["threshold_operacional"])
VERSAO = IDENTIDADE["identificacao"]["versao"]
MODEL_ID = IDENTIDADE["identificacao"]["model_id"]

# Contadores simples no padrão Prometheus (em produção: prometheus_client).
_ESTADO = {"requests": 0, "errors": 0, "latency_ms_sum": 0.0, "latency_ms_count": 0}

app = FastAPI(
    title="CrediFlow PD API",
    description="Serving do modelo de probabilidade de inadimplência (30 dias).",
    version=VERSAO,
)


# ---------------------------------------------------------------------------
# 2. Contrato de entrada (schema validado pelo Pydantic)
# ---------------------------------------------------------------------------
class ClienteInput(BaseModel):
    """Payload mínimo para inferência.

    Os atributos demográficos são opcionais: o modelo não os utiliza como
    features (foram excluídos por decisão de governança), mas eles são aceitos
    e registrados para auditoria de fairness.
    """

    limite_credito: float = Field(ge=0, description="Limite de crédito (NT$)")
    idade: int = Field(default=40, ge=18, le=100, description="Idade em anos")

    sexo: Literal["Masculino", "Feminino", "Não informado"] = "Não informado"
    escolaridade: Literal[
        "Pós-graduação", "Universidade", "Ensino médio", "Outros"
    ] = "Outros"
    estado_civil: Literal["Casado", "Solteiro", "Outros"] = "Outros"

    atraso_0: int = Field(ge=-2, le=9, description="Atraso no mês atual")
    atraso_2: int = Field(ge=-2, le=9)
    atraso_3: int = Field(ge=-2, le=9)
    atraso_4: int = Field(ge=-2, le=9)
    atraso_5: int = Field(ge=-2, le=9)
    atraso_6: int = Field(ge=-2, le=9)

    fatura_1: float
    fatura_2: float
    fatura_3: float
    fatura_4: float
    fatura_5: float
    fatura_6: float

    pagamento_1: float = Field(ge=0)
    pagamento_2: float = Field(ge=0)
    pagamento_3: float = Field(ge=0)
    pagamento_4: float = Field(ge=0)
    pagamento_5: float = Field(ge=0)
    pagamento_6: float = Field(ge=0)


class Predicao(BaseModel):
    probabilidade_inadimplencia: float
    decisao: Literal["fluxo_normal", "revisao_manual"]
    threshold_operacional: float
    versao_modelo: str
    model_id: str
    aviso: str = (
        "Saída de apoio à decisão. Não substitui análise humana e não deve ser "
        "usada para negativa automática de crédito."
    )


# ---------------------------------------------------------------------------
# 3. Middleware de observabilidade (latência, volume, erros)
# ---------------------------------------------------------------------------
@app.middleware("http")
async def medir_requisicoes(request: Request, call_next):
    inicio = time.perf_counter()
    _ESTADO["requests"] += 1
    try:
        resposta = await call_next(request)
    except Exception:
        _ESTADO["errors"] += 1
        raise
    duracao_ms = (time.perf_counter() - inicio) * 1000
    _ESTADO["latency_ms_sum"] += duracao_ms
    _ESTADO["latency_ms_count"] += 1
    resposta.headers["X-Model-Version"] = VERSAO
    resposta.headers["X-Latency-Ms"] = f"{duracao_ms:.2f}"
    return resposta


# ---------------------------------------------------------------------------
# 4. Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", tags=["operacao"])
def health():
    """Liveness probe: processo vivo e modelo carregado."""
    return {"status": "ok", "modelo_carregado": MODELO is not None, "versao": VERSAO}


@app.get("/ready", tags=["operacao"])
def ready():
    """Readiness probe: artefato e identidade acessíveis."""
    return {
        "status": "ready" if MODEL_PATH.exists() and IDENTITY_PATH.exists() else "not_ready",
        "artefato": MODEL_PATH.name,
        "identidade": IDENTITY_PATH.name,
    }


@app.get("/model-info", tags=["governanca"])
def model_info():
    """Retorna a ficha resumida de identidade do modelo em produção."""
    return {
        "model_id": MODEL_ID,
        "versao": VERSAO,
        "nome": IDENTIDADE["identificacao"]["nome"],
        "risco": IDENTIDADE["governanca"]["nivel_risco"],
        "threshold": THRESHOLD,
        "metricas_teste": IDENTIDADE["desempenho"]["metricas_teste"],
        "uso_previsto": IDENTIDADE["uso"]["previsto"],
        "uso_proibido": IDENTIDADE["uso"]["proibido"],
        "aprovacoes": IDENTIDADE["governanca"]["aprovacoes"],
    }


@app.post("/predict", response_model=Predicao, tags=["inferencia"])
def predict(cliente: ClienteInput, response: Response):
    """Calcula a probabilidade de inadimplência e a decisão operacional."""
    inicio = time.perf_counter()
    dados = pd.DataFrame([cliente.model_dump()])
    probabilidade = float(MODELO.predict_proba(dados)[0, 1])
    latencia_ms = (time.perf_counter() - inicio) * 1000

    decisao = "revisao_manual" if probabilidade >= THRESHOLD else "fluxo_normal"
    response.headers["X-Inference-Ms"] = f"{latencia_ms:.2f}"

    return Predicao(
        probabilidade_inadimplencia=round(probabilidade, 6),
        decisao=decisao,
        threshold_operacional=THRESHOLD,
        versao_modelo=VERSAO,
        model_id=MODEL_ID,
    )


@app.get("/metrics", tags=["operacao"])
def metrics():
    """Métricas no formato de texto do Prometheus (para scraping)."""
    lat_media = (
        _ESTADO["latency_ms_sum"] / _ESTADO["latency_ms_count"]
        if _ESTADO["latency_ms_count"]
        else 0.0
    )
    corpo = (
        "# HELP model_requests_total Total de requisições HTTP.\n"
        "# TYPE model_requests_total counter\n"
        f"model_requests_total {_ESTADO['requests']}\n"
        "# HELP model_errors_total Total de erros HTTP.\n"
        "# TYPE model_errors_total counter\n"
        f"model_errors_total {_ESTADO['errors']}\n"
        "# HELP model_request_duration_ms_avg Latência média em ms.\n"
        "# TYPE model_request_duration_ms_avg gauge\n"
        f"model_request_duration_ms_avg {lat_media:.3f}\n"
        "# HELP model_info_info Versão do modelo em produção.\n"
        "# TYPE model_info_info gauge\n"
        f'model_info_info{{versao="{VERSAO}",model_id="{MODEL_ID}"}} 1\n'
    )
    return Response(content=corpo, media_type="text/plain; version=0.0.4")
