# -*- coding: utf-8 -*-
"""
monitorar_drift.py
==================
Monitoramento contínuo de drift de dados e drift de conceito (camada MLOps).
Calcula PSI por feature comparando lote de referência com lote atual.
"""
from __future__ import annotations

import argparse, hashlib, json, sys, uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra"))
from app.features import criar_features  # mesmo caminho de módulo do pickle e da API

RAIZ = Path(__file__).resolve().parents[1]
BASES = RAIZ / "bases"
ARTEFATOS = RAIZ / "artefatos"
ARTEFATOS.mkdir(parents=True, exist_ok=True)

LIMITE_PSI_ALERTA = 0.10
LIMITE_PSI_CRITICO = 0.25


def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()


def registrar_auditoria(etapa: str, acao: str, status: str, entradas: dict, saidas: dict, detalhe: str) -> None:
    trilha = ARTEFATOS / "trilha_monitoramento.jsonl"  # separada da trilha fechada do notebook
    registro = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "etapa": etapa, "acao": acao, "status": status,
        "entradas": entradas, "saidas": saidas,
        "detalhe": detalhe,
        "execucao_id": f"drift-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}",
    }
    with open(trilha, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False, default=str) + "\n")
    print(f"[AUDIT] {etapa} | {acao} | {status}")


def calcular_psi(esperado: np.ndarray, atual: np.ndarray, buckets: int = 10) -> float:
    q = np.linspace(0, 100, buckets + 1)
    breakpoints = np.unique(np.percentile(esperado, q))
    if len(breakpoints) < 2:
        breakpoints = np.array([esperado.min() - 1e-9, esperado.max() + 1e-9])

    dist_esperado = np.histogram(esperado, bins=breakpoints)[0] / len(esperado)
    dist_atual = np.histogram(atual, bins=breakpoints)[0] / len(atual)

    dist_esperado = np.clip(dist_esperado, 1e-6, 1.0)
    dist_atual = np.clip(dist_atual, 1e-6, 1.0)
    return float(np.sum((dist_atual - dist_esperado) * np.log(dist_atual / dist_esperado)))


def classificar_psi(psi: float) -> str:
    if psi >= LIMITE_PSI_CRITICO:
        return "CRITICO"
    if psi >= LIMITE_PSI_ALERTA:
        return "ALERTA"
    return "ESTAVEL"


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitoramento de drift CrediFlow PD")
    parser.add_argument("--referencia", required=True, help="CSV de referência (produção estável)")
    parser.add_argument("--atual", required=True, help="CSV do lote atual para comparação")
    parser.add_argument("--alvo", default="inadimplente", help="Coluna alvo (opcional, para drift de conceito)")
    args = parser.parse_args()

    execucao_id = f"drift-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    print(f"[Drift] Iniciando monitoramento: {execucao_id}")

    registrar_auditoria(
        "6.1", "inicio_monitoramento_drift", "OK",
        entradas={"referencia": args.referencia, "atual": args.atual},
        saidas={"execucao_id": execucao_id},
        detalhe="Monitoramento de drift iniciado",
    )

    df_ref = pd.read_csv(args.referencia)
    df_atual = pd.read_csv(args.atual)

    print(f"[Drift] Referência: {df_ref.shape[0]:,} linhas | Atual: {df_atual.shape[0]:,} linhas")

    colunas_feature = [c for c in df_ref.columns if c != args.alvo]

    psi_por_feature = {}
    for coluna in colunas_feature:
        if df_ref[coluna].dtype in [np.int64, np.float64, np.int32, np.float32]:
            psi = calcular_psi(df_ref[coluna].values, df_atual[coluna].values)
            psi_por_feature[coluna] = {
                "psi": round(psi, 4),
                "status": classificar_psi(psi),
                "medio_referencia": float(df_ref[coluna].mean()),
                "medio_atual": float(df_atual[coluna].mean()),
            }

    psi_max = max((v["psi"] for v in psi_por_feature.values()), default=0.0)
    feature_critica = max(psi_por_feature, key=lambda k: psi_por_feature[k]["psi"], default=None)
    status_geral = classificar_psi(psi_max)

    drift_conceito = None
    if args.alvo in df_ref.columns and args.alvo in df_atual.columns:
        taxa_ref = float(df_ref[args.alvo].mean())
        taxa_atual = float(df_atual[args.alvo].mean())
        drift_conceito = {
            "taxa_referencia": round(taxa_ref, 4),
            "taxa_atual": round(taxa_atual, 4),
            "diferenca_pontos_percentuais": round((taxa_atual - taxa_ref) * 100, 2),
        }

    report = {
        "execucao_id": execucao_id,
        "data_monitoramento_utc": datetime.now(timezone.utc).isoformat(),
        "referencia": args.referencia,
        "atual": args.atual,
        "psi_maximo": round(psi_max, 4),
        "feature_mais_afetada": feature_critica,
        "status_geral": status_geral,
        "limite_alerta": LIMITE_PSI_ALERTA,
        "limite_critico": LIMITE_PSI_CRITICO,
        "psi_por_feature": psi_por_feature,
        "drift_conceito": drift_conceito,
        "recomendacao": (
            "Investigar causa-raiz e avaliar retreino." if status_geral != "ESTAVEL"
            else "Sem drift significativo detectado."
        ),
    }

    report_path = ARTEFATOS / "drift_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    registrar_auditoria(
        "6.2", "relatorio_drift", "OK",
        entradas={"referencia_hash": sha256_arquivo(Path(args.referencia)), "atual_hash": sha256_arquivo(Path(args.atual))},
        saidas={"psi_maximo": psi_max, "status": status_geral},
        detalhe=f"Drift máximo: {psi_max:.4f} ({status_geral})",
    )

    print(f"[Drift] PSI máximo: {psi_max:.4f} | Status: {status_geral}")
    print(f"[Drift] Feature mais afetada: {feature_critica}")
    print(f"[Drift] Relatório salvo: {report_path.name}")
    print(f"[Drift] Recomendação: {report['recomendacao']}")
    return 0 if status_geral == "ESTAVEL" else 1


if __name__ == "__main__":
    raise SystemExit(main())