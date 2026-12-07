# -*- coding: utf-8 -*-
"""
retreinar_modelo.py
===================
Pipeline de retreino do modelo CrediFlow PD (camada MLOps).

Princípios (iguais aos do notebook; qualquer divergência é bug):
  1. MESMO pipeline e MESMOS hiperparâmetros do notebook (HistGradientBoosting,
     max_iter=350, learning_rate=0.05, max_leaf_nodes=31, l2=1.0, seed 42).
  2. O threshold vem da VALIDAÇÃO, pelo quantil (1 - capacidade): com capacidade
     de 25%, o corte é o quantil 0,75 dos scores — nunca o teste, nunca o 0,25.
  3. Fluxo: ajusta no treino -> define threshold na validação -> reajusta em
     treino+validação -> avalia UMA vez no teste.
  4. Gate com regra de NÃO REGRESSÃO contra a produção, taxa de seleção na
     capacidade operacional e fairness em TODOS os atributos (não em "algum").
  5. O retreino NUNCA promove: no máximo gera um candidato para staging.
     Se o candidato for idêntico ao de produção (mesmo hash ou mesmas predições), nada é publicado
     e o resultado é "REPRODUZIDO_SEM_MUDANCA" (prova de reprodutibilidade).
  6. A trilha do retreino fica em artefatos/trilha_retreino.jsonl, separada da
     trilha do notebook (que tem contagem fechada de eventos).

Uso:
    python scripts/retreinar_modelo.py --gatilho politica --justificativa "Revisão periódica"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

RAIZ = Path(__file__).resolve().parents[1]
# Importar como "app.features" mantém o caminho do módulo no pickle idêntico ao
# do notebook e da API (importar como "features" quebraria o serving).
sys.path.insert(0, str(RAIZ / "infra"))
from app.features import COLS_DERIVADAS, COLS_PROTEGIDAS, criar_features  # noqa: E402

ARTEFATOS = RAIZ / "artefatos"
SPLITS = RAIZ / "bases" / "splits"
SEED = 42

LIMITES = {
    "custo_fn": 1000.0, "custo_fp": 150.0, "capacidade_operacional": 0.25,
    "auc_min": 0.75, "pr_auc_min": 0.50, "recall_min": 0.50, "brier_max": 0.18,
    "di_min": 0.65, "eo_max": 0.20,
    "queda_auc_max": 0.005, "alta_brier_max": 0.002,
    "tolerancia_selecao": 0.02, "queda_di_max": 0.02,
}

HIPERPARAMETROS = dict(
    max_iter=350, learning_rate=0.05, max_leaf_nodes=31,
    l2_regularization=1.0, early_stopping=False, random_state=SEED,
)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()


class Trilha:
    """Trilha de auditoria do retreino (um execucao_id por execução)."""

    def __init__(self) -> None:
        self.execucao_id = f"retreino-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
        self.caminho = ARTEFATOS / "trilha_retreino.jsonl"

    def registrar(self, etapa: str, acao: str, status: str, entradas=None, saidas=None, detalhe: str = "") -> None:
        registro = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "etapa": etapa, "acao": acao, "status": status,
            "entradas": entradas or {}, "saidas": saidas or {}, "detalhe": detalhe,
            "execucao_id": self.execucao_id,
        }
        with open(self.caminho, "a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False, default=str) + "\n")
        print(f"[AUDIT] {etapa} | {acao} | {status}")


# ---------------------------------------------------------------------------
# Modelo (idêntico ao notebook, etapa 4.2)
# ---------------------------------------------------------------------------
def colunas_modelo(colunas_brutas: list[str]) -> list[str]:
    return [c for c in colunas_brutas if c not in COLS_PROTEGIDAS] + COLS_DERIVADAS


def construir_pipeline(colunas_num: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        [("numericas", Pipeline([("imputacao", SimpleImputer(strategy="median"))]), colunas_num)],
        remainder="drop",
    )
    return Pipeline([
        ("features", FunctionTransformer(criar_features, validate=False)),
        ("preprocessamento", pre),
        ("classificador", HistGradientBoostingClassifier(**HIPERPARAMETROS)),
    ])


# ---------------------------------------------------------------------------
# Métricas, fairness e gate (funções puras — cobertas por tests/test_retreino.py)
# ---------------------------------------------------------------------------
def calcular_metricas(y_true, prob, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "brier": float(brier_score_loss(y_true, prob)),
        "log_loss": float(log_loss(y_true, prob, labels=[0, 1])),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "acuracia": float((y_true == pred).mean()),
        "threshold": float(threshold),
        "taxa_selecao": float(pred.mean()),
    }


def custo_medio(y_true, prob, threshold: float, custo_fn: float, custo_fp: float) -> float:
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(prob) >= threshold
    fn = int(((~pred) & (y_true == 1)).sum())
    fp = int((pred & (y_true == 0)).sum())
    return float((custo_fn * fn + custo_fp * fp) / len(y_true))


def threshold_por_capacidade(prob_validacao, capacidade: float) -> float:
    """Threshold que seleciona `capacidade` da carteira: quantil (1 - capacidade) dos scores.

    Com capacidade = 25% o corte é o quantil 0,75. (O quantil 0,25 selecionaria 75%.)
    """
    return float(np.quantile(np.asarray(prob_validacao, dtype=float), 1 - capacidade))


def classificar_fairness(di: float, eo: float) -> str:
    if di >= 0.80 and eo <= 0.10:
        return "OK"
    if di >= LIMITES["di_min"] and eo <= LIMITES["eo_max"]:
        return "ATENCAO"
    return "CRITICO"


def avaliar_fairness(X: pd.DataFrame, y, prob, threshold: float) -> dict:
    """Mesma definição do notebook (4.13): DI = min/max da taxa de seleção; EO = max-min do TPR;
    só grupos com n >= 200; atributos: sexo, faixa_idade, escolaridade, estado_civil."""
    base = X.copy()
    base["y"] = np.asarray(y).astype(int)
    base["pred"] = (np.asarray(prob) >= threshold).astype(int)
    base["faixa_idade"] = pd.cut(base["idade"], bins=[20, 29, 39, 49, 100],
                                 labels=["21-29", "30-39", "40-49", "50+"])
    resumo = {}
    for atributo in ["sexo", "faixa_idade", "escolaridade", "estado_civil"]:
        grupos = []
        for _, d in base.groupby(atributo, observed=True):
            if len(d) >= 200:
                grupos.append((float(d["pred"].mean()), float(d.loc[d["y"] == 1, "pred"].mean())))
        if len(grupos) < 2:
            continue
        sel = [g[0] for g in grupos]
        tpr = [g[1] for g in grupos]
        di, eo = min(sel) / max(sel), max(tpr) - min(tpr)
        resumo[atributo] = {"di": float(di), "eo": float(eo), "status": classificar_fairness(di, eo),
                            "n_grupos_elegiveis": len(grupos)}
    resumo["geral"] = {"min_di": float(min(v["di"] for v in resumo.values())),
                       "max_eo": float(max(v["eo"] for v in resumo.values()))}
    return resumo


def avaliar_gate_retreino(cand: dict, prod: dict, fair_cand: dict, fair_prod: dict, lim: dict = LIMITES) -> dict:
    """Gate do retreino. Todos os critérios são bloqueantes."""
    criterios: list[dict] = []

    def add(nome, valor, op, limite):
        ok = valor >= limite if op == ">=" else valor <= limite
        criterios.append({"criterio": nome, "valor": float(valor), "operador": op,
                          "limite": float(limite), "status": "PASS" if ok else "FAIL"})

    add("roc_auc", cand["roc_auc"], ">=", lim["auc_min"])
    add("pr_auc", cand["pr_auc"], ">=", lim["pr_auc_min"])
    add("recall", cand["recall"], ">=", lim["recall_min"])
    add("brier", cand["brier"], "<=", lim["brier_max"])
    # Não regressão contra a produção
    add("queda_de_auc_vs_producao", prod["roc_auc"] - cand["roc_auc"], "<=", lim["queda_auc_max"])
    add("alta_de_brier_vs_producao", cand["brier"] - prod["brier"], "<=", lim["alta_brier_max"])
    # Capacidade operacional (a revisão humana comporta ~25% da carteira)
    add("desvio_taxa_selecao_vs_capacidade", abs(cand["taxa_selecao"] - lim["capacidade_operacional"]),
        "<=", lim["tolerancia_selecao"])
    # Fairness: TODOS os atributos precisam respeitar o contrato
    for atributo, v in fair_cand.items():
        if atributo == "geral":
            continue
        add(f"fairness_di_{atributo}", v["di"], ">=", lim["di_min"])
        add(f"fairness_eo_{atributo}", v["eo"], "<=", lim["eo_max"])
    add("queda_de_di_minimo_vs_producao",
        fair_prod["geral"]["min_di"] - fair_cand["geral"]["min_di"], "<=", lim["queda_di_max"])

    aprovado = all(c["status"] == "PASS" for c in criterios)
    return {"resultado": "APROVADO" if aprovado else "REPROVADO", "criterios": criterios}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def registrar_no_registry(entrada: dict) -> None:
    caminho = ARTEFATOS / "registro_modelos.json"
    if not caminho.exists():
        return
    reg = json.loads(caminho.read_text(encoding="utf-8"))
    modelo = reg["models"]["creditflow-pd"]
    modelo.setdefault("retreinos", []).append(entrada)
    reg["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    caminho.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Retreino CrediFlow PD (gate de não regressão)")
    ap.add_argument("--gatilho", required=True, choices=["psi", "auc", "fairness", "politica", "custo", "periodico"])
    ap.add_argument("--justificativa", required=True)
    ap.add_argument("--base-treino", default=str(SPLITS / "treino.csv"))
    ap.add_argument("--base-validacao", default=str(SPLITS / "validacao.csv"))
    ap.add_argument("--base-teste", default=str(SPLITS / "teste.csv"))
    args = ap.parse_args()

    trilha = Trilha()
    print(f"[Retreino] Execução {trilha.execucao_id} | gatilho={args.gatilho}")
    trilha.registrar("1", "inicio", "OK", {"gatilho": args.gatilho, "justificativa": args.justificativa})

    def carregar(p: str):
        d = pd.read_csv(p)
        y = d["inadimplente"].astype(int)
        return d.drop(columns=["inadimplente", "indice_original"], errors="ignore"), y

    X_tr, y_tr = carregar(args.base_treino)
    X_va, y_va = carregar(args.base_validacao)
    X_te, y_te = carregar(args.base_teste)
    cols = colunas_modelo(list(X_tr.columns))
    trilha.registrar("2", "carga_dados", "OK",
                     {"treino": len(X_tr), "validacao": len(X_va), "teste": len(X_te)},
                     {"hash_treino": sha256_arquivo(Path(args.base_treino)),
                      "hash_teste": sha256_arquivo(Path(args.base_teste))})

    # 1) ajusta no treino e define o threshold na VALIDAÇÃO (quantil 1 - capacidade)
    capacidade = LIMITES["capacidade_operacional"]
    m_val = construir_pipeline(cols).fit(X_tr, y_tr)
    threshold = threshold_por_capacidade(m_val.predict_proba(X_va)[:, 1], capacidade)
    trilha.registrar("3", "threshold_por_capacidade", "OK", {"capacidade": capacidade},
                     {"threshold": threshold, "quantil": 1 - capacidade})

    # 2) refit em treino+validação e avaliação única no teste
    modelo = construir_pipeline(cols).fit(pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va]))
    prob_te = modelo.predict_proba(X_te)[:, 1]
    metricas = calcular_metricas(y_te, prob_te, threshold)
    metricas["custo_medio_cliente"] = custo_medio(y_te, prob_te, threshold, LIMITES["custo_fn"], LIMITES["custo_fp"])
    fair_cand = avaliar_fairness(X_te, y_te, prob_te, threshold)
    trilha.registrar("4", "avaliacao_no_teste", "OK", {"n_teste": len(X_te)},
                     {k: metricas[k] for k in ("roc_auc", "pr_auc", "brier", "recall", "taxa_selecao")})

    # 3) referência de produção
    prod = json.loads((ARTEFATOS / "metricas.json").read_text(encoding="utf-8"))["teste"]
    fair_prod = json.loads((ARTEFATOS / "fairness_resumo.json").read_text(encoding="utf-8"))
    gate = avaliar_gate_retreino(metricas, prod, fair_cand, fair_prod)

    # 4) identidade do candidato: hash do binário vs. produção
    destino_tmp = ARTEFATOS / "_candidato_tmp.joblib"
    joblib.dump(modelo, destino_tmp)
    hash_cand = sha256_arquivo(destino_tmp)
    hash_prod = sha256_arquivo(ARTEFATOS / "modelo_pd.joblib")
    versao_cand = None
    # Reprodução = mesmo binário OU predições idênticas no teste (o pickle pode variar
    # byte a byte entre ambientes sem mudar o modelo).
    prob_prod = joblib.load(ARTEFATOS / "modelo_pd.joblib").predict_proba(X_te)[:, 1]
    reproduz = bool(hash_cand == hash_prod or np.max(np.abs(prob_prod - prob_te)) < 1e-9)
    if reproduz:
        destino_tmp.unlink()
        resultado = "REPRODUZIDO_SEM_MUDANCA" if gate["resultado"] == "APROVADO" else "REPROVADO"
        artefato = None
    else:
        versao_cand = f"1.0.1-candidato-{datetime.now(timezone.utc):%Y%m%d}"
        (ARTEFATOS / "candidatos").mkdir(exist_ok=True)
        artefato = ARTEFATOS / "candidatos" / f"modelo_pd_{versao_cand}.joblib"
        destino_tmp.replace(artefato)
        resultado = "APROVADO_PARA_STAGING" if gate["resultado"] == "APROVADO" else "REPROVADO"

    saida = {
        "modelo": "creditflow-pd", "execucao_id": trilha.execucao_id,
        "gatilho": args.gatilho, "justificativa": args.justificativa,
        "data_retreino_utc": datetime.now(timezone.utc).isoformat(),
        "versao_producao": "1.0.0", "versao_candidato": versao_cand,
        "hash_producao": hash_prod, "hash_candidato": hash_cand, "reproduz_producao": None,
        "hiperparametros": HIPERPARAMETROS,
        "threshold_operacional": threshold,
        "resultado": resultado,
        "gate": gate,
        "metricas_teste": metricas,
        "metricas_producao": {k: prod[k] for k in ("roc_auc", "pr_auc", "brier", "recall", "taxa_selecao")},
        "fairness_candidato": fair_cand,
        "promocao": "Nunca automática: exige staging, smoke test, Comitê de Risco e DPO (simulados neste trabalho).",
    }
    saida["reproduz_producao"] = reproduz
    (ARTEFATOS / "quality_gate_retreino.json").write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    (ARTEFATOS / "metricas_retreino.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    trilha.registrar("5", "gate_de_retreino", "OK" if gate["resultado"] == "APROVADO" else "REPROVADO",
                     {"criterios": len(gate["criterios"])}, {"resultado": resultado, "hash_candidato": hash_cand})
    registrar_no_registry({
        "execucao_id": trilha.execucao_id, "data_utc": saida["data_retreino_utc"], "gatilho": args.gatilho,
        "resultado": resultado, "hash_candidato": hash_cand, "igual_a_producao": reproduz,
        "artefato": str(artefato.relative_to(RAIZ)) if artefato else None,
    })

    print(f"[Retreino] Resultado: {resultado} | AUC {metricas['roc_auc']:.4f} | Brier {metricas['brier']:.4f} "
          f"| seleção {metricas['taxa_selecao']:.2%} | {'reproduz a produção' if reproduz else 'DIFERE da produção'}")
    return 0 if resultado in ("REPRODUZIDO_SEM_MUDANCA", "APROVADO_PARA_STAGING") else 1


if __name__ == "__main__":
    raise SystemExit(main())
