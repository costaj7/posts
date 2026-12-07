# -*- coding: utf-8 -*-
"""
exportar_metricas_modelo.py
===========================
Elo que faltava entre o MLOps e o Prometheus: as regras de alerta de MODELO e de
DADOS (QuedaAUC, DriftSignificativo, FairnessDegradada, DadosDesatualizados)
dependem de métricas que a API de serving NÃO emite — a API só mede serviço
(requisições, erros, latência). Este job em lote lê as evidências do MLOps/DataOps
e publica as métricas em formato Prometheus.

Saídas:
  - artefatos/metricas_modelo.prom   (formato textfile; sempre gerado)
  - Pushgateway (opcional):  --pushgateway http://localhost:9091

Fonte de cada métrica (dono da evidência):
  model_roc_auc                      MLOps    artefatos/metricas.json (holdout; em produção, janela mensal rotulada)
  model_drift_psi                    MLOps    artefatos/drift_report.json (PSI máximo do lote estável)
  model_fairness_disparate_impact    MLOps    artefatos/fairness_resumo.json (DI mínimo)
  model_fairness_equal_opportunity   MLOps    artefatos/fairness_resumo.json (EO máximo)
  model_selection_rate               MLOps    artefatos/metricas.json
  data_freshness_hours               DataOps  bases/manifesto_base.json (data de processamento)
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ART = RAIZ / "artefatos"


def ler(caminho: Path) -> dict:
    return json.loads(caminho.read_text(encoding="utf-8"))


def montar_metricas(agora: datetime | None = None) -> dict[str, tuple[float, str]]:
    agora = agora or datetime.now(timezone.utc)
    metricas = ler(ART / "metricas.json")
    drift = ler(ART / "drift_report.json")
    fair = ler(ART / "fairness_resumo.json")
    manifesto = ler(RAIZ / "bases" / "manifesto_base.json")
    processado = datetime.fromisoformat(manifesto["data_processamento_utc"])
    horas = (agora - processado).total_seconds() / 3600
    return {
        "model_roc_auc": (metricas["teste"]["roc_auc"], "ROC AUC no holdout / janela de monitoramento."),
        "model_drift_psi": (drift["lote_estavel"]["max_psi"], "PSI máximo entre as features monitoradas."),
        "model_fairness_disparate_impact": (fair["geral"]["min_di"], "Menor DI entre os atributos auditados."),
        "model_fairness_equal_opportunity": (fair["geral"]["max_eo"], "Maior diferença de TPR entre grupos."),
        "model_selection_rate": (metricas["teste"]["taxa_selecao"], "Taxa de seleção para revisão humana."),
        "data_freshness_hours": (max(horas, 0.0), "Horas desde o último processamento da base."),
    }


def formatar_prometheus(metricas: dict[str, tuple[float, str]]) -> str:
    linhas = []
    for nome, (valor, ajuda) in metricas.items():
        linhas += [f"# HELP {nome} {ajuda}", f"# TYPE {nome} gauge", f"{nome} {valor:.6f}"]
    return "\n".join(linhas) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Exporta métricas de modelo/dados para o Prometheus")
    ap.add_argument("--pushgateway", help="URL do Pushgateway, ex.: http://localhost:9091")
    args = ap.parse_args()

    corpo = formatar_prometheus(montar_metricas())
    (ART / "metricas_modelo.prom").write_text(corpo, encoding="utf-8")
    print(corpo)
    if args.pushgateway:
        req = urllib.request.Request(
            f"{args.pushgateway.rstrip('/')}/metrics/job/creditflow_pd_modelo",
            data=corpo.encode("utf-8"), method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            print(f"[Pushgateway] HTTP {r.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
