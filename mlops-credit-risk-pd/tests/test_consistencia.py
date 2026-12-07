# -*- coding: utf-8 -*-
"""Consistência entre código, artefatos, infra e documentação (o que um auditor conferiria)."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import re
import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ART = RAIZ / "artefatos"
sys.path.insert(0, str(RAIZ / "infra"))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def js(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


class TestHashes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ident = js(ART / "model_identity.json")
        cls.registry = js(ART / "registro_modelos.json")

    def test_hash_do_modelo_em_todos_os_lugares(self):
        h = sha(ART / "modelo_pd.joblib")
        self.assertEqual(h, self.ident["artefato"]["sha256"])
        versoes = {v["version"]: v for v in self.registry["models"]["creditflow-pd"]["versions"]}
        self.assertEqual(h, versoes["1.0.0"]["hash_sha256"])
        self.assertIn(h, (RAIZ / "DOCUMENTACAO.md").read_text(encoding="utf-8"))
        self.assertIn(h, (ART / "model_card.md").read_text(encoding="utf-8"))

    def test_hash_do_deployment_k8s(self):
        txt = (RAIZ / "infra" / "k8s" / "deployment.yaml").read_text(encoding="utf-8")
        m = re.search(r'mlops/artifact-sha256:\s*"([0-9a-f]{64})"', txt)
        self.assertIsNotNone(m, "anotação com hash real ausente (placeholder?)")
        self.assertEqual(m.group(1), self.ident["artefato"]["sha256"])

    def test_hash_da_base_e_dos_splits(self):
        man = js(RAIZ / "bases" / "manifesto_base.json")
        self.assertEqual(sha(RAIZ / "bases" / "credit_default_uci.csv"), man["hash_sha256_csv"])
        self.assertEqual(man["hash_sha256_csv"], self.ident["dados"]["hash_sha256"])
        for nome, info in self.ident["dados"]["split"].items():
            self.assertEqual(sha(RAIZ / info["arquivo"]), info["hash_sha256"], nome)

    def test_threshold_unico(self):
        thr = js(ART / "threshold.json")["threshold_operacional"]
        self.assertAlmostEqual(thr, self.ident["desempenho"]["threshold_operacional"], places=12)


class TestTrilhaEResumo(unittest.TestCase):
    def test_eventos_batem_com_o_jsonl(self):
        linhas = [l for l in (ART / "trilha_auditoria.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        resumo = js(ART / "resumo_execucao.json")
        self.assertEqual(resumo["eventos_de_auditoria"], len(linhas))
        self.assertEqual({json.loads(l)["execucao_id"] for l in linhas}, {resumo["execucao_id"]})

    def test_gate_aprovado_e_alertas_registrados(self):
        gate = js(ART / "quality_gate.json")
        self.assertEqual(gate["resultado"], "APROVADO")
        self.assertIn("alertas_nao_bloqueantes", gate)


def br(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


class TestDocumentacaoSincronizada(unittest.TestCase):
    """Os números da documentação e do README precisam bater com os artefatos."""

    @classmethod
    def setUpClass(cls):
        cls.doc = (RAIZ / "DOCUMENTACAO.md").read_text(encoding="utf-8")
        cls.readme = (RAIZ / "README.md").read_text(encoding="utf-8")
        cls.m = js(ART / "metricas.json")
        cls.smoke = js(ART / "api_smoke_test.json")
        cls.ident = js(ART / "model_identity.json")
        cls.resumo = js(ART / "resumo_execucao.json")

    def test_metricas_principais(self):
        t = self.m["teste"]
        for texto in (self.doc, self.readme):
            for v in (t["roc_auc"], t["pr_auc"], t["recall"], t["brier"]):
                self.assertIn(br(v), texto)

    def test_latencias(self):
        for texto in (self.doc, self.readme):
            self.assertIn(br(self.m["latencia"]["p95_ms"], 2), texto)
            self.assertIn(br(self.smoke["latencia_api_p95_ms"], 2), texto)

    def test_run_id_e_eventos(self):
        self.assertIn(self.ident["identificacao"]["run_id"], self.doc)
        self.assertIn(f"{self.resumo['eventos_de_auditoria']} eventos", self.doc)
        self.assertIn(f"{self.resumo['eventos_de_auditoria']} eventos", self.readme)

    def test_hashes_da_base_e_splits_na_doc(self):
        d = self.ident["dados"]
        self.assertIn(d["hash_sha256"], self.doc)
        for info in d["split"].values():
            self.assertIn(info["hash_sha256"], self.doc)

    def test_fairness_e_calibracao(self):
        f = js(ART / "fairness_resumo.json")
        cal = js(ART / "calibracao.json")
        self.assertIn(br(f["escolaridade"]["di"], 3), self.doc)
        self.assertIn(br(f["faixa_idade"]["eo"], 3), self.doc)
        self.assertIn(br(cal["ece"]), self.doc)
        self.assertEqual(cal["status"], "BEM_CALIBRADO")


class TestModelCard(unittest.TestCase):
    def test_hiperparametros_e_ciclo_de_vida(self):
        card = (ART / "model_card.md").read_text(encoding="utf-8")
        for chave in ["max_iter", "learning_rate", "max_leaf_nodes", "l2_regularization", "random_state"]:
            self.assertIn(chave, card)
        for secao in ["Hiperparâmetros", "Calibração", "Retreino e descontinuação", "Critérios de descontinuação"]:
            self.assertIn(secao, card)
        self.assertNotIn("probabilidade calibrada", card)  # só vale com ECE medido

    def test_hiperparametros_no_notebook_iguais_ao_retreino(self):
        ident = js(ART / "model_identity.json")
        hp = ident["modelo"]["hiperparametros"]
        import importlib.util
        spec = importlib.util.spec_from_file_location("rt", RAIZ / "scripts" / "retreinar_modelo.py")
        rt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rt)
        for k, v in rt.HIPERPARAMETROS.items():
            self.assertEqual(hp[k], v, k)


class TestHigiene(unittest.TestCase):
    EXT = {".md", ".py", ".yml", ".yaml", ".tf", ".json", ".txt"}
    PROIBIDOS = ["SUBSTITUIR", "FIXME", "123456789012", "XXXX", "admin/admin"]  # + palavra TODO (regex)

    def test_sem_placeholders_nem_residuos_de_versao(self):
        ruins = []
        for p in RAIZ.rglob("*"):
            rel = p.relative_to(RAIZ).as_posix()
            if (not p.is_file() or p.suffix not in self.EXT or rel.startswith(("bases/", "artefatos/historico/", "tests/"))
                    or "ipynb_checkpoints" in rel or rel == "notebook/MLOps_Model_Identity.ipynb"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if rel == "DOCUMENTACAO.md":  # o histórico V3→V4 cita, de propósito, os defeitos corrigidos
                a, b = txt.index("### 8.3.1"), txt.index("## 9. Limitações")
                txt = txt[:a] + txt[b:]
            for s in self.PROIBIDOS + ["V0/", "raiz V0"]:
                if s in txt:
                    ruins.append((rel, s))
            if re.search(r"\bTODO\b", txt):
                ruins.append((rel, "TODO"))
        self.assertEqual(ruins, [])

    def test_notebook_executado_sem_erros(self):
        nb = js(RAIZ / "notebook" / "MLOps_Model_Identity.ipynb")
        codigo = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertTrue(all(c.get("execution_count") for c in codigo))
        erros = [o for c in codigo for o in c.get("outputs", []) if o.get("output_type") == "error"]
        self.assertEqual(erros, [])


@unittest.skipUnless(md.version("scikit-learn") == "1.7.2", "artefato .joblib exige scikit-learn 1.7.2")
class TestModeloVsFairness(unittest.TestCase):
    def test_fairness_do_script_igual_ao_do_notebook(self):
        """A função de fairness do retreino reproduz o fairness_resumo.json do notebook."""
        import importlib.util
        import joblib
        import pandas as pd
        spec = importlib.util.spec_from_file_location("rt", RAIZ / "scripts" / "retreinar_modelo.py")
        rt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rt)
        te = pd.read_csv(RAIZ / "bases" / "splits" / "teste.csv")
        y = te.pop("inadimplente")
        te = te.drop(columns=["indice_original"])
        modelo = joblib.load(ART / "modelo_pd.joblib")
        thr = js(ART / "threshold.json")["threshold_operacional"]
        fair = rt.avaliar_fairness(te, y, modelo.predict_proba(te)[:, 1], thr)
        ref = js(ART / "fairness_resumo.json")
        for atributo in ["sexo", "faixa_idade", "escolaridade", "estado_civil"]:
            self.assertAlmostEqual(fair[atributo]["di"], ref[atributo]["di"], places=9)
            self.assertAlmostEqual(fair[atributo]["eo"], ref[atributo]["eo"], places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
