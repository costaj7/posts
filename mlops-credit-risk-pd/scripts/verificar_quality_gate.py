# -*- coding: utf-8 -*-
"""
verificar_quality_gate.py
=========================
Quality gate de MLOps: lê as evidências geradas pelo notebook e decide se a
versão do modelo pode ser promovida. É o mesmo gate usado no CI/CD.

Critérios (contrato do modelo v1.0.0):
  ROC AUC >= 0.75 | PR AUC >= 0.50 | Recall >= 0.50 | Brier <= 0.18
  Fairness: DI >= 0.65 e EO <= 0.20 (grupos com n >= 200)
  Drift estável: PSI máximo <= 0.10
  Latência p95 <= 200 ms
  Artefato com hash + documentação presente

Saída: artefatos/quality_gate_ci.json + exit code 0/1.
(O quality_gate.json do notebook, com stage e aprovações, não é sobrescrito.)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ART = RAIZ / "artefatos"


def ler_json(nome: str) -> dict:
    caminho = ART / nome
    if not caminho.exists():
        return {}
    return json.loads(caminho.read_text(encoding="utf-8"))


def main() -> int:
    metricas = ler_json("metricas.json")
    identidade = ler_json("model_identity.json")
    drift = ler_json("drift_report.json")
    fairness = ler_json("fairness_resumo.json")

    teste = metricas.get("teste", {})
    latencia = metricas.get("latencia", {})
    geral_fair = fairness.get("geral", {})

    criterios = [
        ("roc_auc", teste.get("roc_auc"), ">=", 0.75),
        ("pr_auc", teste.get("pr_auc"), ">=", 0.50),
        ("recall", teste.get("recall"), ">=", 0.50),
        ("brier", teste.get("brier"), "<=", 0.18),
        ("fairness_di_min", geral_fair.get("min_di"), ">=", 0.65),
        ("fairness_eo_max", geral_fair.get("max_eo"), "<=", 0.20),
        ("psi_max_estavel", drift.get("lote_estavel", {}).get("max_psi"), "<=", 0.10),
        ("latencia_p95_ms", latencia.get("p95_ms"), "<=", 200.0),
    ]

    resultados = []
    for nome, valor, operador, limite in criterios:
        if valor is None:
            ok = False
            detalhe = "evidência ausente"
        else:
            ok = valor >= limite if operador == ">=" else valor <= limite
            detalhe = f"{valor:.4f} {operador} {limite}"
        resultados.append(
            {"criterio": nome, "status": "PASS" if ok else "FAIL", "detalhe": detalhe}
        )

    hash_artefato = identidade.get("artefato", {}).get("sha256")
    resultados.append(
        {
            "criterio": "artefato_hash",
            "status": "PASS" if hash_artefato else "FAIL",
            "detalhe": (hash_artefato or "ausente")[:16] + "...",
        }
    )
    docs = [
        RAIZ / "artefatos" / "model_card.md",
        RAIZ / "artefatos" / "datasheet.md",
        RAIZ / "DOCUMENTACAO.md",
    ]
    resultados.append(
        {
            "criterio": "documentacao",
            "status": "PASS" if all(d.exists() for d in docs) else "FAIL",
            "detalhe": ", ".join(d.name for d in docs if d.exists()) or "ausente",
        }
    )

    # Alertas NÃO bloqueantes (regra dos 4/5 e EO > 0,10): exigem uso restrito e plano de mitigação.
    alertas = []
    for atributo, v in fairness.items():
        if atributo == "geral":
            continue
        if v.get("di", 1.0) < 0.80:
            alertas.append(f"{atributo}: DI {v['di']:.3f} < 0,80 (regra dos 4/5)")
        if v.get("eo", 0.0) > 0.10:
            alertas.append(f"{atributo}: EO {v['eo']:.3f} > 0,10")

    aprovado = all(r["status"] == "PASS" for r in resultados)
    saida = {
        "modelo": identidade.get("identificacao", {}).get("model_id", "creditflow-pd"),
        "versao": identidade.get("identificacao", {}).get("versao", "1.0.0"),
        "data_gate_utc": datetime.now(timezone.utc).isoformat(),
        "resultado": "APROVADO" if aprovado else "REPROVADO",
        "criterios": resultados,
        "alertas_nao_bloqueantes": alertas,
    }
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "quality_gate_ci.json").write_text(
        json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for r in resultados:
        print(f"[{r['status']}] {r['criterio']}: {r['detalhe']}")
    for a in alertas:
        print(f"[ALERTA] {a}")
    print(f"\nResultado do quality gate: {saida['resultado']}")
    return 0 if aprovado else 1


if __name__ == "__main__":
    raise SystemExit(main())
