# CrediFlow PD 30d — MLOps para modelo de risco de crédito

> **What:** End-to-end MLOps for a 30-day probability-of-default (credit risk) model, with explicit DataOps / MLOps / DevOps separation, fairness and drift monitoring, and governed promotion. *Academic group project (MBA in AI & Analytics, FGV); the company is fictional and the data is public (UCI Default of Credit Card Clients).*
>
> **Stack:** Python, scikit-learn (HistGradientBoosting), FastAPI, Docker, Kubernetes, Terraform, Prometheus/Grafana, GitHub Actions CI/CD.
>
> **Results (holdout, 5,993 clients):** ROC AUC 0.78 · PR AUC 0.55 · Brier 0.135 · API p95 latency 24 ms · technical quality gate passed.

Trabalho em grupo do **Módulo 11 — MLOps** do MBA em Inteligência Artificial e
Analytics Aplicados a Negócios (FGV). Projeto **acadêmico**: aprovações humanas
e de privacidade são simuladas.

O projeto documenta, de ponta a ponta, a identidade de um modelo de risco de
crédito e a infraestrutura necessária para operá-lo — separando explicitamente
**DataOps**, **MLOps** e **DevOps**. A fintech **CrediFlow Pay** é fictícia; a
base é pública e real.

| Item | Definição |
|---|---|
| Modelo | `creditflow-pd` v1.0.0 |
| Tarefa | Probabilidade de inadimplência em 30 dias |
| Base | UCI *Default of Credit Card Clients* (ID 350) — 30.000 registros, 29.965 após deduplicação |
| Decisão apoiada | Priorização de 25% da carteira para revisão humana |
| Estágio | `producao_restrita` (aprovações humanas simuladas para fins acadêmicos) |
| Algoritmo | `HistGradientBoostingClassifier` (scikit-learn 1.7.2); hiperparâmetros em `artefatos/model_card.md` §1.1 |
| Artefato | `artefatos/modelo_pd.joblib` — SHA-256 `18591b4c…decaf5` |

## Autoria

Trabalho em grupo de 3 integrantes, entregue no MBA. Esta pasta é mantida por
**João Pedro de Alencar Costa** (trilha MLOps / Decision Science).

## Resultados no holdout (5.993 clientes)

| Indicador | Resultado | Critério do contrato |
|---|---|---|
| ROC AUC | **0,7827** | >= 0,75 |
| PR AUC | **0,5536** | >= 0,50 |
| Recall no threshold operacional | **0,5709** | >= 0,50 |
| Brier score | **0,1350** | <= 0,18 |
| Latência p95 (modelo) | **6,28 ms** | <= 200 ms |
| Latência p95 (API HTTP) | **24,10 ms** | <= 200 ms |
| Calibração (ECE) | **0,0120** | <= 0,02 |
| Fairness — DI mínimo | **0,7227** | >= 0,65 |
| Fairness — EO máximo | **0,1546** | <= 0,20 |
| PSI máximo no lote estável | **0,0039** | <= 0,10 |

O quality gate técnico foi **aprovado**, mas a promoção é restrita: há
disparidade residual por escolaridade (DI 0,723) e faixa etária (EO 0,155); uma mitigação por *reweighing* foi testada e **não adotada** (ganho de DI insuficiente). O
modelo **não pode** ser usado para negativa automática — apenas para priorizar
revisão humana, com explicação e direito de contestação.

## O que está nesta entrega

| Caminho | Conteúdo |
|---|---|
| `DOCUMENTACAO.md` | Documento principal: identidade, infraestrutura, segregação, governança, runbook, evidências e histórico de revisões V3→V4 (§8.5) |
| `Relatorio_MLOps_Model_Identity.pdf` | Versão imprimível do documento (capa, sumário, diagramas em paisagem) |
| `notebook/MLOps_Model_Identity.ipynb` | Notebook executado (94 células, 44 de código, sem erros) — fonte primária dos números |
| `bases/` | Base versionada, dicionário, manifesto de linhagem, splits e base de monitoramento |
| `artefatos/` | Modelo, métricas, identidade, fairness, drift, quality gate, registry e trilha de auditoria |
| `figuras/` | Figuras geradas pelo notebook |
| `infra/` | API FastAPI, Docker, Kubernetes, Terraform e Prometheus |
| `scripts/` | Preparação da base, quality gates, retreino, exportação de métricas ao Prometheus e geração do PDF |
| `tests/` | Unidade, contrato da API, retreino e consistência entre artefatos, infra e documentação |
| `docs/runbook.md` | Runbook operacional referenciado pelos alertas do Prometheus |
| `.github/workflows/` | Pipeline CI/CD com jobs separados por trilha (referência; no repositório `posts` ele fica dentro da pasta do projeto e não é executado pelo GitHub) |

## Pré-requisitos

- Python **3.13**
- `pip` (use o `requirements.txt` da raiz: o `.joblib` é um pickle do scikit-learn e **só carrega com a versão 1.7.2**)
- (Opcional) Docker e Docker Compose para a stack de serving
- (Opcional) `kubectl` e `terraform` para os manifestos de infraestrutura

## Início rápido

```bash
# 0. Entrar na pasta do projeto (dentro do repositório costaj7/posts)
cd mlops-credit-risk-pd

# 1. Ambiente (versões fixadas)
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Preparar a base (idempotente; reaproveita bases/raw/ ou baixa da UCI; grava CSV com LF)
python scripts/preparar_base.py

# 3. Executar o notebook de ponta a ponta (treino, avaliação, calibração, fairness, drift)
jupyter nbconvert --to notebook --execute --inplace \
    notebook/MLOps_Model_Identity.ipynb \
    --ExecutePreprocessor.timeout=1800

# 4. Quality gates (os mesmos do CI)
python scripts/validar_dados.py
python scripts/verificar_quality_gate.py

# 5. Retreino com gate de não regressão (nunca promove; gera trilha própria)
python scripts/retreinar_modelo.py --gatilho periodico --justificativa "Revisão periódica"

# 6. Métricas de modelo e dados para o Prometheus (AUC, PSI, DI/EO, frescor)
python scripts/exportar_metricas_modelo.py

# 7. Testes
python -m unittest discover -s tests -v

# 8. Regenerar o relatório PDF a partir de DOCUMENTACAO.md
python scripts/gerar_relatorio_pdf.py
```

> **Windows:** o `nbconvert` pode retornar código 1 por um `KeyError` no *resource tracker* do `joblib` ao encerrar o processo, mesmo tendo gravado o notebook corretamente. Valide pelos testes (`tests/test_consistencia.py` confere células sem erro e `execution_count` preenchido). Os hashes SHA-256 de CSV/JSON são idênticos entre sistemas porque o repositório fixa LF (`.gitattributes`).

## API de serving

A API é deliberadamente fina: carrega o pipeline versionado, aplica o threshold
aprovado e devolve probabilidade + decisão. Não há regra de negócio duplicada.

```bash
# Execução local (o --app-dir coloca infra/ no sys.path, necessário para
# resolver app.features.criar_features referenciado pelo joblib)
uvicorn app.main:app --app-dir infra --host 0.0.0.0 --port 8000
```

| Endpoint | Uso |
|---|---|
| `GET /health` | Liveness probe |
| `GET /ready` | Readiness probe (artefato e identidade acessíveis) |
| `GET /model-info` | Ficha resumida de identidade e governança |
| `POST /predict` | Probabilidade de inadimplência + decisão |
| `GET /metrics` | Métricas em formato Prometheus |

Exemplo de chamada:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "limite_credito": 50000, "idade": 35,
    "sexo": "Feminino", "escolaridade": "Universidade", "estado_civil": "Solteiro",
    "atraso_0": 0, "atraso_2": 0, "atraso_3": 0, "atraso_4": 0, "atraso_5": 0, "atraso_6": 0,
    "fatura_1": 20000, "fatura_2": 18000, "fatura_3": 17000,
    "fatura_4": 16000, "fatura_5": 15000, "fatura_6": 14000,
    "pagamento_1": 2000, "pagamento_2": 1800, "pagamento_3": 1500,
    "pagamento_4": 1500, "pagamento_5": 1000, "pagamento_6": 1000
  }'
```

Stack local com observabilidade:

```bash
cp .env.example .env     # defina GRAFANA_ADMIN_PASSWORD (não há senha padrão)
docker compose --env-file .env -f infra/docker-compose.yml up --build
# API:        http://localhost:8000/docs
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3000 (usuário admin; senha do .env)
# Pushgateway: http://localhost:9091  (python scripts/exportar_metricas_modelo.py --pushgateway http://localhost:9091)
```

## Segregação das trilhas

| Trilha | Pergunta que responde | Artefatos principais |
|---|---|---|
| **DataOps** | O dado é confiável, íntegro e atual? | `bases/manifesto_base.json`, `artefatos/contrato_dados.json`, `artefatos/linhagem_dados.json` |
| **MLOps** | O modelo é bom, justo e reproduzível? | `artefatos/experimentos.jsonl`, `metricas.json`, `fairness_resumo.json`, `model_identity.json` |
| **DevOps** | O serviço é seguro, observável e disponível? | `infra/`, `.github/workflows/`, `artefatos/api_smoke_test.json`, métricas Prometheus |

A colaboração acontece por **contratos e evidências**, não por sobreposição de
papéis. O detalhamento (RACI, handoffs, fronteiras de decisão) está em
`DOCUMENTACAO.md`.

## Trilha de auditoria

`artefatos/trilha_auditoria.jsonl` contém **39 eventos** da execução atual do notebook (conferido por teste). Cada
execução completa cria um `execucao_id` único e rotaciona a trilha anterior para
`artefatos/historico/` — nada é apagado. Retreino e monitoramento gravam em trilhas próprias (`trilha_retreino.jsonl`, `trilha_monitoramento.jsonl`). O campo `eventos_de_auditoria` em
`artefatos/resumo_execucao.json` bate exatamente com o número de linhas do JSONL.

## Limitações conscientes

- Base histórica de 2005, de Taiwan; não representa a população atual da CrediFlow Pay.
- Split aleatório por ausência de data individual; produção exige validação temporal.
- Matriz de custos é premissa, não contabilidade.
- Fairness medida em quatro atributos; renda e região não estavam disponíveis. O DI de escolaridade não tem folga estatística sobre o piso (IC95% no `DOCUMENTACAO.md` §5.2).
- Sem busca de hiperparâmetros; custos unitários em R$ são premissas (a base está em NT$).
- Aprovação humana e de privacidade (DPO) são **simuladas** para fins acadêmicos.
- Sem explicabilidade local por cliente (SHAP/LIME) nesta versão.
- Sem teste de carga e caos; latência medida em ambiente local.

## Referências

- UCI Machine Learning Repository — *Default of Credit Card Clients* (ID 350).
- scikit-learn 1.7.2 — `HistGradientBoostingClassifier`, `Pipeline`, `ColumnTransformer`.
- Kamiran, F.; Calders, T. (2012). *Data preprocessing techniques for classification without discrimination* (reweighing).
- ReportLab — geração do relatório PDF.
- FastAPI / Uvicorn — serving.
- Prometheus / Grafana — observabilidade.
- Documentação completa: [`DOCUMENTACAO.md`](DOCUMENTACAO.md).
- Runbook operacional: [`docs/runbook.md`](docs/runbook.md).
