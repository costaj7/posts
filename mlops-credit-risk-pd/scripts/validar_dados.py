# -*- coding: utf-8 -*-
"""
validar_dados.py
================
Quality gate de DataOps executado no CI antes de qualquer treino.

Verifica:
  1. existência da base e do manifesto de linhagem;
  2. integridade do hash SHA-256 (a base não mudou sem nova versão);
  3. contrato de dados (nulos, domínio do alvo, categorias, ranges);
  4. taxa de inadimplência dentro da faixa esperada.

Saída: artefatos/contrato_dados.json + código de saída 0/1.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
BASE = RAIZ / "bases" / "credit_default_uci.csv"
MANIFESTO = RAIZ / "bases" / "manifesto_base.json"
SAIDA = RAIZ / "artefatos" / "contrato_dados.json"


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def main() -> int:
    if not BASE.exists() or not MANIFESTO.exists():
        print("[DataOps] ERRO: base ou manifesto ausente.")
        return 1

    manifesto = json.loads(MANIFESTO.read_text(encoding="utf-8"))
    df = pd.read_csv(BASE)

    verificacoes = []

    def add(nome: str, ok: bool, detalhe: str, critico: bool = True) -> None:
        verificacoes.append(
            {
                "regra": nome,
                "status": "PASS" if ok else "FAIL",
                "detalhe": detalhe,
                "critico": critico,
            }
        )

    hash_atual = sha256(BASE)
    add(
        "integridade_hash",
        hash_atual == manifesto["hash_sha256_csv"],
        f"atual={hash_atual[:16]}... esperado={manifesto['hash_sha256_csv'][:16]}...",
    )
    add("volume", len(df) >= 25_000, f"{len(df):,} linhas")
    add("unicidade", not df.duplicated().any(), f"{int(df.duplicated().sum())} duplicatas")
    add("sem_nulos", not df.isna().any().any(), f"{int(df.isna().sum().sum())} nulos")
    add("alvo_binario", set(df["inadimplente"].unique()) <= {0, 1}, "domínio {0,1}")
    taxa = float(df["inadimplente"].mean())
    add("taxa_alvo", 0.15 <= taxa <= 0.30, f"{taxa:.2%}")
    add("idade", df["idade"].between(18, 100).all(), f"[{df['idade'].min()}, {df['idade'].max()}]")
    add("limite", (df["limite_credito"] >= 0).all(), ">= 0")
    add(
        "categorias",
        set(df["sexo"].unique()) <= {"Masculino", "Feminino"}
        and set(df["escolaridade"].unique())
        <= {"Pós-graduação", "Universidade", "Ensino médio", "Outros"}
        and set(df["estado_civil"].unique()) <= {"Casado", "Solteiro", "Outros"},
        "domínios categóricos válidos",
    )
    add(
        "atrasos",
        all(df[c].between(-2, 9).all() for c in df.columns if c.startswith("atraso_")),
        "[-2, 9]",
    )

    resultado = pd.DataFrame(verificacoes)
    print(resultado.to_string(index=False))

    criticos_ok = resultado.loc[resultado["critico"], "status"].eq("PASS").all()
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(
        json.dumps(
            {
                "dataset": manifesto["dataset_id"],
                "versao": manifesto["versao"],
                "data_validacao_utc": datetime.now(timezone.utc).isoformat(),
                "hash_sha256": hash_atual,
                "linhas": len(df),
                "taxa_inadimplencia": round(taxa, 6),
                "verificacoes": verificacoes,
                "resultado": "APROVADO" if criticos_ok else "REPROVADO",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[DataOps] Contrato salvo em {SAIDA}")
    print(f"[DataOps] Resultado: {'APROVADO' if criticos_ok else 'REPROVADO'}")
    return 0 if criticos_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
