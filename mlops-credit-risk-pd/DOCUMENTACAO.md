# Documentação de Identidade de Modelo e Infraestrutura

## CrediFlow PD 30d — risco de inadimplência com governança ponta a ponta

**MBA em Inteligência Artificial e Analytics Aplicados a Negócios**  
Módulo 11 — MLOps | Trabalho em Grupo | **Entrega V4** (modelo `creditflow-pd` v1.0.0) | Dezembro de 2026

| Item | Definição |
|---|---|
| Modelo | `creditflow-pd` v1.0.0 |
| Tarefa | Classificação binária: probabilidade de inadimplência em 30 dias |
| Base | UCI *Default of Credit Card Clients* — 30.000 registros, 29.965 após deduplicação |
| Decisão apoiada | Priorização de 25% da carteira para revisão humana de limite |
| Estágio | `producao_restrita` (aprovação humana simulada para fins acadêmicos) |
| Artefato | `artefatos/modelo_pd.joblib` — SHA-256 `18591b4cf4088c7a759484d66187a9e77f792780bced9cecc2e95ce732decaf5` |
| Base versionada | SHA-256 `6660668a3bef6693800e4aff2f644ceda679347f7b8330b53fc35384cb3f7ed2` |

## Autoria

Trabalho em grupo de 3 integrantes, entregue no MBA. Este repositório é mantido por
**João Pedro de Alencar Costa** (trilha MLOps / Decision Science).

---

## Sumário executivo

Este trabalho documenta a identidade de um modelo de risco de crédito e a infraestrutura necessária para operá-lo, separando explicitamente **DataOps**, **MLOps** e **DevOps**. O modelo foi treinado, avaliado e promovido com evidências reproduzíveis; o notebook executado é a fonte primária dos números e a trilha de auditoria registra 39 eventos com timestamp, hashes e status.

**Resultados principais no holdout (5.993 clientes):**

| Indicador | Resultado | Critério do contrato |
|---|---|---|
| ROC AUC | **0,7827** | >= 0,75 |
| PR AUC | **0,5536** | >= 0,50 |
| Recall no threshold operacional | **0,5709** | >= 0,50 |
| Brier score | **0,1350** | <= 0,18 |
| Latência p95 (modelo) | **6,28 ms** | <= 200 ms |
| Latência p95 (API HTTP) | **24,10 ms** | <= 200 ms |
| Fairness — DI mínimo | **0,7227** | >= 0,65 |
| Fairness — EO máximo | **0,1546** | <= 0,20 |
| PSI máximo no lote estável | **0,0039** | <= 0,10 |

**O que mudou da V3 para a V4:** retreino corrigido e testado (o da V3 selecionava 75% da carteira e aprovava mesmo assim), hiperparâmetros, calibração (ECE) e ciclo de vida no model card, fairness em quatro atributos com tentativa de mitigação, métricas de modelo/dados exportadas ao Prometheus, infraestrutura sem placeholders, CI com testes e deploy de produção. A lista completa está em §8.5.

**Decisão:** o quality gate técnico foi **aprovado** e a versão foi promovida para `producao_restrita`. A restrição é deliberada: há disparidade residual por escolaridade (DI 0,723) e por faixa etária (EO 0,155). O modelo **não pode** ser usado para negativa automática; ele apenas prioriza revisão humana, com explicação e direito de contestação.

**Impacto econômico simulado:** com a matriz de custos documentada (FN R$ 1.000; FP R$ 150), o custo médio cai de R$ 221,26 por cliente (aprovar todos) para R$ 113,97 — economia de R$ 107,29 por cliente, ou **R$ 10,73 milhões** em uma carteira de 100 mil clientes. Esse número usa "aprovar todos" como referência, que é um piso fraco. Contra o baseline logístico (R$ 115,76 por cliente, no mesmo threshold), o ganho incremental do modelo é de **R$ 1,79 por cliente** (R$ 179 mil em 100 mil clientes) — esta é a medida honesta do valor do algoritmo candidato; o restante do ganho vem de ter qualquer modelo de priorização. É uma simulação de cenário, não uma projeção contábil.

---

## 1. Contexto, escopo e critérios de sucesso

### 1.1 Situação de negócio

A **CrediFlow Pay** (fintech fictícia) emite cartão de crédito para cerca de 1,2 milhão de clientes. A área de Crédito quer reduzir perdas com inadimplência sem recorrer a negativa automática. A hipótese é usar um modelo de *probability of default* (PD) para **ordenar o risco** e priorizar uma fila de revisão humana de limite.

### 1.2 Decisão apoiada

- A equipe de análise revisa **25% da carteira por ciclo**.
- O modelo não decide sozinho: ele produz uma probabilidade e uma prioridade.
- O threshold é definido por **capacidade operacional** (quantil 75% dos scores de validação), não por 0,5.
- A decisão final é humana, registrada e contestável.

### 1.3 Matriz de custos

| Erro | Interpretação | Custo unitário |
|---|---|---|
| Falso negativo (FN) | Não sinalizar um cliente que vai inadimplir | R$ 1.000 (perda esperada de principal) |
| Falso positivo (FP) | Sinalizar um bom pagador para revisão | R$ 150 (custo operacional da revisão) |

A matriz é uma premissa de negócio documentada. O notebook mostra a curva de custo e o custo mínimo teórico (R$ 96,92 em threshold 0,12), evidenciando o custo da restrição de capacidade.

### 1.4 Critérios de sucesso

| Dimensão | Métrica | Limite |
|---|---|---|
| Discriminação | ROC AUC (teste) | >= 0,75 |
| Discriminação | PR AUC (teste) | >= 0,50 |
| Operação | Recall no threshold | >= 0,50 |
| Calibração | Brier | <= 0,18 |
| Fairness | DI | >= 0,65 |
| Fairness | EO | <= 0,20 |
| Estabilidade | PSI no lote estável | <= 0,10 |
| Serving | Latência p95 | <= 200 ms |

### 1.5 Fora de escopo

- Negativa automática de crédito, definição de preço, taxa ou limite final.
- Uso como score regulatório oficial sem validação independente.
- Decisões sem revisão humana e sem possibilidade de contestação.
- Generalização para outros produtos, países ou períodos sem nova validação.

### 1.6 Marco regulatório

- **LGPD** (Lei 13.709/2018): minimização, finalidade, transparência e revisão de decisões automatizadas (art. 20).
- **Res. CMN 4.966/2021**: classificação e mensuração de risco de crédito.
- **Res. Bacen 4.658/2018**: segurança cibernética e continuidade.
- **Estatuto do Idoso** e normas antidiscriminação: atenção a impactos por faixa etária.

---

## 2. Identidade do modelo

### 2.1 Cartão de identidade (ID card)

| Campo | Valor |
|---|---|
| `model_id` | `creditflow-pd` |
| Nome | CrediFlow PD 30 dias |
| Versão | `1.0.0` (semântica: MAJOR.MINOR.PATCH) |
| Tarefa | Classificação binária |
| Alvo | `inadimplente` (1 = inadimplência em 30 dias) |
| Framework | scikit-learn 1.7.2 |
| Algoritmo | `HistGradientBoostingClassifier` (scikit-learn), em pipeline de três etapas (features → imputação → classificador) |
| Objetivo de negócio | Ordenar o risco de inadimplência em 30 dias para priorizar 25% da carteira em revisão humana de limite, reduzindo perdas sem negativa automática |
| Formato | Pipeline completo em `joblib` |
| Run de origem | `run-20261202213722-6d73a4` |
| Stage | `producao_restrita` |
| Risco | Alto |
| Supervisão humana | Obrigatória |
| Dono de negócio | Diretoria de Crédito |
| Dono técnico | Squad de Decision Science |
| Dono de dados | Engenharia de Dados |
| Privacidade | DPO |

- **Artefato:** `artefatos/modelo_pd.joblib`
- **SHA-256:** `18591b4cf4088c7a759484d66187a9e77f792780bced9cecc2e95ce732decaf5`
- **Tamanho:** 1.307.282 bytes (1.31 MB).

O hash é a identidade imutável do binário. Qualquer alteração no arquivo invalida a promoção e exige nova versão.

### 2.1.1 Algoritmo e hiperparâmetros

| Hiperparâmetro | Valor | Observação |
|---|---|---|
| `class_weight` | `None` |
| `early_stopping` | `False` |
| `l2_regularization` | `1.0` |
| `learning_rate` | `0.05` |
| `loss` | `log_loss` |
| `max_bins` | `255` |
| `max_depth` | `None` |
| `max_iter` | `350` |
| `max_leaf_nodes` | `31` |
| `min_samples_leaf` | `20` |
| `random_state` | `42` |

Os valores acima são lidos do objeto treinado (`model_identity.json`, bloco `modelo.hiperparametros`) e são **os mesmos** usados por `scripts/retreinar_modelo.py` — um teste automatizado (`tests/test_consistencia.py`) falha se divergirem. Escolhas deliberadas: `early_stopping=False` (determinismo: sem split interno aleatório) e `random_state=42` (mesmo modelo, bit a bit, a cada execução). Não houve busca de hiperparâmetros: o ganho esperado era pequeno diante do risco de overfitting no holdout, e a decisão fica registrada como limitação (§9.1). O baseline (`0.1.0`) é uma `LogisticRegression(max_iter=3000)` com `StandardScaler`.

**Features:** 25 numéricas = 19 originais (limite, 6 atrasos, 6 faturas, 6 pagamentos) + 6 derivadas (`utilizacao_limite`, `atraso_maximo`, `qtd_atrasos`, `pagamento_total`, `fatura_total`, `ratio_pagamento_fatura`). Sexo, escolaridade, estado civil e idade **não** entram no modelo.

### 2.1.2 Calibração

O pipeline não tem calibrador explícito. Em vez de afirmar "probabilidade calibrada", o notebook (etapa 4.11b) mede: **ECE = 0,0120** em 10 decis (limite aceito: 0,02), erro máximo por decil 0,0234, inclinação de calibração 0,916 e intercepto -0,061. Status: `BEM_CALIBRADO`. O score pode ser lido como probabilidade no holdout medido; a afirmação precisa ser revalidada a cada retreino e a cada mudança de população.

### 2.2 Versionamento

| Versão | Estágio | Papel |
|---|---|---|
| `0.1.0` | `archived` | Baseline logístico, mantido para comparação |
| `1.0.0` | `producao_restrita` | Candidato promovido com restrições |

Regras de versionamento:

- **MAJOR:** mudança de target, de política de decisão ou de contrato de dados incompatível.
- **MINOR:** nova feature, novo modelo ou mudança de threshold aprovada.
- **PATCH:** correção de bug, re-treino sem mudança de escopo ou de contrato.

Toda versão precisa de: hash do artefato, hash da base, run_id, métricas, fairness, model card, datasheet e aprovação registrada.

Os retreinos executados são registrados em `registro_modelos.json` (lista `retreinos`) com gatilho, resultado e hash — inclusive os que **não** geram nova versão. O retreino de reprodutibilidade da V4 (`REPRODUZIDO_SEM_MUDANCA`) reconstruiu o modelo do zero e obteve predições idênticas às de produção, o que prova que o pipeline é determinístico e que o artefato pode ser auditado por reexecução.

### 2.3 Linhagem

```text
UCI (zip) 
  -> bases/raw/default_of_credit_card_clients.zip
  -> bases/credit_default_uci.csv (limpeza + deduplicação)
  -> bases/splits/{treino,validacao,teste}.csv (60/20/20 estratificado)
  -> pipeline de features (infra/app/features.py)
  -> artefatos/modelo_pd.joblib
  -> artefatos/model_identity.json
  -> artefatos/registro_modelos.json
  -> API /predict
```

Hashes dos splits:

| Split | SHA-256 |
|---|---|
| Treino | `e018f10f80b5faace68fe89a038cbaa8ad9263f854d1fe521c6471977e9df177` |
| Validação | `7bb5671efade1dda89e339c52ef417c8debfc49c6d8a4d9b237d2d6e319d5d33` |
| Teste | `b085ecaff3ff3d7c92cacd42872b22888c534b77008cea4d1aac55486df0a716` |

**Limitação metodológica:** a base pública não tem data individual por cliente; o split é aleatório e estratificado. Em produção, a validação deve ser **out-of-time** (treinar no passado, testar no futuro) para capturar mudanças de comportamento e de macroeconomia.

### 2.4 Propriedade e responsabilidades

| Papel | Responsabilidade |
|---|---|
| Business owner (Diretoria de Crédito) | Define apetite de risco, capacidade operacional e matriz de custos. |
| Technical owner (Decision Science) | Treina, avalia, documenta e monitora o modelo. |
| Data owner (Engenharia de Dados) | Garante contrato, qualidade, frescor e linhagem dos dados. |
| Plataforma/SRE | Garante serving, CI/CD, observabilidade e segurança. |
| DPO | Avalia base legal, minimização, transparência e contestação. |
| Comitê de Risco | Aprova promoção, restrições e mudanças de política. |

### 2.5 Uso previsto e uso proibido

**Uso previsto**

- Priorizar clientes para revisão humana de limite.
- Apoiar a decisão de crédito com probabilidade calibrada.
- Monitorar risco de carteira em ciclos mensais.

**Uso proibido**

- Negativa automática de crédito sem revisão humana.
- Definição de preço, taxa ou limite final sem validação do comitê.
- Uso fora do público e do produto validados.
- Decisão sobre pessoas sem explicação e contestação.

### 2.6 Governança, risco e aprovações

| Papel | Status | Observação |
|---|---|---|
| MLOps/Plataforma | Aprovado | Artefato versionado e quality gate executável. |
| Comitê de Risco | Aprovado com restrições (simulado) | Uso restrito a priorização com revisão humana; sem negativa automática. |
| DPO/Privacidade | Aprovado com condições (simulado) | Exige DPIA, base legal documentada e canal de contestação. |

**Transparência:** as aprovações humana e de privacidade são **simulações acadêmicas**. Em produção, exigem comitê real, DPIA e parecer jurídico. O stage `producao_restrita` reflete essa condição, não uma liberação regulatória.

### 2.7 Contrato de monitoramento

| Métrica | Alerta | Crítico | Ação |
|---|---|---|---|
| PSI por feature | >= 0,10 | >= 0,25 | Investigar causa; avaliar retreino. |
| AUC mensal (janela rotulada de 30 dias) | < 0,76 | < 0,75 | Alerta: antecipar retreino. Crítico: incidente; rollback se confirmado. |
| DI | < 0,80 | < 0,65 | Alerta: uso restrito + mitigação (**estado atual: em alerta**). Crítico: suspender uso ampliado. |
| EO | > 0,10 | > 0,20 | Alerta: revisar grupos (**estado atual: em alerta, idade**). Crítico: mitigar antes de continuar. |
| Latência p95 | > 150 ms | > 200 ms | Escalar HPA; investigar dependência. |
| Frescor dos dados | > 24 h | > 36 h | Acionar DataOps; bloquear scoring se necessário. |

**Por que o alerta de AUC é 0,76 e não 0,78.** O AUC do holdout é 0,7827 e o da validação cruzada é 0,7738 (± 0,0088). Um alerta em 0,78 já nasceria disparado; o alerta em 0,76 deixa uma margem de ~1 desvio-padrão da CV acima do piso contratual de 0,75. O AUC mensal só pode ser calculado quando os rótulos de 30 dias amadurecem, portanto tem defasagem de um ciclo — daí o PSI (sem rótulo) ser o alarme antecipado.

**Fairness já está em alerta, por desenho.** Com DI de escolaridade 0,723 e EO de idade 0,155, o modelo opera sob alerta conhecido, aprovado com restrições. O alerta `FairnessAbaixoRegra45` tem severidade `info` para não gerar ruído; o que dispara incidente é cruzar o piso crítico.

Gatilhos de retreino: PSI > 0,25 por dois ciclos; AUC < 0,75 (alerta em < 0,76); DI < 0,65 ou EO > 0,20; mudança de política de crédito ou da matriz de custos.

### 2.8 Ciclo de vida: retreino, promoção e descontinuação

**Regras do gate de retreino** (`scripts/retreinar_modelo.py`; todas bloqueantes):

| Regra | Limite |
|---|---|
| Qualidade absoluta | AUC >= 0,75; PR AUC >= 0,50; Recall >= 0,50; Brier <= 0,18 |
| Não regressão vs. produção | queda de AUC <= 0,005; alta de Brier <= 0,002 |
| Capacidade operacional | taxa de seleção em 25% ± 2 p.p. |
| Fairness | **todos** os atributos com DI >= 0,65 e EO <= 0,20; queda do DI mínimo vs. produção <= 0,02 |

O retreino **nunca promove**: gera no máximo um candidato para staging, que segue o fluxo de aprovação (§3.4). O threshold é recalculado na validação pelo quantil 0,75 dos scores (capacidade de 25%).

**Critérios de descontinuação** (o modelo sai de produção e vai para `archived`, mantido por 90 dias para rollback):

1. AUC < 0,75 confirmada em duas janelas mensais consecutivas, sem recuperação após retreino.
2. DI < 0,65 ou EO > 0,20 persistente após mitigação.
3. Mudança regulatória ou de produto que invalide o escopo validado (§1.5).
4. Substituição por versão MAJOR aprovada pelo Comitê de Risco.
5. Incidente SEV-1 de decisão em massa errada sem causa-raiz comprovada.
6. Ausência de revalidação por mais de 12 meses (**revalidação anual obrigatória**, mesmo sem alertas).

---

## 3. Infraestrutura

A infraestrutura foi desenhada em três camadas com contratos explícitos. O objetivo é que cada trilha possa evoluir sem quebrar as outras, e que qualquer incidente tenha um dono claro.

### 3.1 Infraestrutura de dados (DataOps)

| Componente | Implementação neste trabalho | Equivalente de produção |
|---|---|---|
| Fontes | Base pública UCI + contexto CRM fictício | Core bancário, CRM, bureau, open finance |
| Ingestão | `scripts/preparar_base.py` idempotente | Airflow/Dagster + conectores |
| Zona bruta | `bases/raw/` | S3 `raw/` com versionamento e KMS |
| Zona analítica | `bases/credit_default_uci.csv` | S3 `silver/` em Parquet/Iceberg |
| Contrato | `artefatos/contrato_dados.json` | Great Expectations/dbt tests |
| Versionamento | SHA-256 + manifesto | DVC/Iceberg + catálogo |
| Splits | `bases/splits/` com hashes | Feature store + time travel |
| Feature store | `infra/app/features.py` (offline/online) | Feast/Tecton |
| Orquestração | Notebook + scripts | Airflow/Dagster/Prefect |
| Qualidade | 10 regras críticas | Soda/Great Expectations + alertas |
| Retenção | Dados brutos versionados; derivados recalculáveis | Política por classe de dado |

**Contrato de dados (resumo):** 29.965 linhas; 0 nulos; 0 duplicatas; alvo binário; taxa de inadimplência 22,13%; idade 21–79; limite >= 0; atrasos em [-2, 9]; categorias conhecidas. Todas as 10 regras críticas passaram.

**Zonas do lakehouse (recomendação):**

- **Raw:** imutável, exatamente como recebido, com hash e metadados de origem.
- **Bronze:** tipagem e padronização de nomes, sem regra de negócio.
- **Silver:** deduplicação, categorias normalizadas, contrato aplicado.
- **Gold:** features de modelo e agregados de monitoramento.

### 3.2 Infraestrutura de modelo (MLOps)

| Componente | Implementação neste trabalho | Equivalente de produção |
|---|---|---|
| Experiment tracking | `artefatos/experimentos.jsonl` | MLflow Tracking/W&B |
| Métricas | `artefatos/metricas.json` | MLflow/Evidently |
| Artefato | `joblib` com pipeline completo | Model Registry + S3 |
| Registry | `artefatos/registro_modelos.json` | MLflow Model Registry |
| Identidade | `artefatos/model_identity.json` | Catálogo de modelos + metadados |
| Model card | `artefatos/model_card.md` | Documentação versionada |
| Datasheet | `artefatos/datasheet.md` | Catálogo de dados |
| Threshold | `artefatos/threshold.json` | Configuração versionada |
| Serving | FastAPI + Docker | KServe/SageMaker/BentoML |
| Monitoramento | PSI/AUC/DI + Prometheus | Evidently + Grafana |
| Retreino | Gatilhos documentados | Pipeline orquestrado + aprovação |

**Pipeline de serving:** o artefato contém `features -> imputação -> classificador`. A função de features vive em `infra/app/features.py`, não no notebook. Essa decisão é essencial: quando a função estava em `__main__`, o `joblib` gravou uma referência não portátil e a API falhou ao carregar o modelo. O erro foi detectado no smoke test e corrigido — um exemplo real de por que o artefato não é “só o `.joblib`”.

### 3.2.1 Coerência modelo ↔ infraestrutura e dimensionamento

A infraestrutura foi dimensionada **a partir das características do modelo escolhido**, não o contrário:

| Característica do modelo (código/artefato) | Decisão de infraestrutura | Evidência |
|---|---|---|
| Gradient boosting em CPU (HGB do scikit-learn); sem GPU, sem deep learning | Nós `m6i.large` (CPU), sem instâncias GPU | `infra/terraform/main.tf` |
| Artefato de 1.3 MB; carga em memória no start | Pod com `requests` 250m CPU / 512 Mi e `limits` 1 CPU / 1 Gi; imagem imutável **embute o `.joblib`** (código + modelo = uma versão) | `infra/Dockerfile`, `deployment.yaml` |
| Inferência unitária: p50 5,9 ms, p95 6,3 ms no modelo; p95 24,1 ms via HTTP | SLO de p95 <= 200 ms com folga de ~8x; 1 worker por pod, escala horizontal por HPA (CPU 65%, 2–10 réplicas) | `notebook` 4.9, `api_smoke_test.json`, `hpa.yaml` |
| Pickle do scikit-learn **exige a mesma versão** do treino (1.7.2) | `requirements` fixados e iguais no notebook, no CI e na imagem | `requirements.txt`, `infra/requirements.txt` |
| `criar_features` é serializada por referência (`app.features`) | A imagem copia `infra/app/` e a API roda como pacote `app` | `infra/app/features.py`, §8.3 |
| Atributos protegidos aceitos pela API mas **ignorados** pelo modelo | Logs de auditoria separados dos logs de aplicação (CloudWatch com KMS) | `main.tf` |

**Dimensionamento (ordem de grandeza).** Carteira de 1,2 milhão de clientes, pontuada uma vez por ciclo mensal: ~40 mil/dia ≈ 0,5 req/s em média; com pico 50x (fechamento de fatura), ~25 req/s. Um pod com p50 de 5,9 ms sustenta ~170 req/s em teoria (1 worker, sem I/O); com desconto de 50% por contenção e serialização HTTP, ~85 req/s. Duas réplicas cobrem o pico com folga e toleram a perda de uma; o HPA existe para picos não previstos, não para o caso nominal. Ressalva: medições feitas em ambiente local (Linux, 2 vCPU), sem teste de carga — o teste de carga está no roadmap (§9.2, P1).

**Papel dos recursos que o modelo "não usa" hoje.** O bucket S3 de artefatos (versionado, com KMS) é a fonte de verdade do registry em produção; a role IRSA concede leitura mínima a ele para o dia em que o carregamento do modelo sair da imagem (roadmap P2). Hoje a imagem é autossuficiente — por isso o `deployment.yaml` não monta volume de modelo.

### 3.3 Infraestrutura de plataforma (DevOps)

| Componente | Implementação | Observação |
|---|---|---|
| Versionamento | Git + revisão | Código, IaC e docs no mesmo repositório |
| CI/CD | `.github/workflows/mlops-ci-cd.yml` | Jobs separados por trilha |
| Container | `infra/Dockerfile` | Non-root, healthcheck, imagem imutável |
| Orquestração | `infra/k8s/` | Deployment, Service, HPA, ConfigMap, NetworkPolicy, ServiceAccount (IRSA) e `kustomization.yaml` (injeta a imagem imutável no deploy) |
| IaC | `infra/terraform/` | S3, KMS, ECR, EKS, CloudWatch, IRSA |
| Observabilidade | Prometheus + Pushgateway + Grafana | A API emite métricas de **serviço**; `scripts/exportar_metricas_modelo.py` emite as de **modelo e dados** (AUC, PSI, DI/EO, frescor) que alimentam os alertas de MLOps/DataOps |
| Segurança | Secrets, KMS, rede, scan | Trivy no CI; IRSA no EKS; OIDC no CI (sem chaves de longa duração); Grafana sem senha padrão (`.env`) |
| Ambientes | dev, staging, production | Promoção com aprovação humana |
| Rollback | Tag imutável anterior | `kubectl rollout undo` + registry; o job de produção desfaz o rollout automaticamente se o smoke test falhar |

**SLOs de serving:**

| SLI | SLO | Alerta |
|---|---|---|
| Disponibilidade | 99,9% mensal | `ApiIndisponivel` |
| Latência p95 | <= 200 ms | `ApiLatenciaAlta` |
| Taxa de erro 5xx | <= 2% | `ApiTaxaErroAlta` |
| Frescor dos dados | <= 24 h | `DadosDesatualizados` |

### 3.4 Ambientes e promoção

| Ambiente | Dados | Modelo | Deploy | Aprovação |
|---|---|---|---|---|
| Dev | Amostra/local | Candidato | Docker Compose | Nenhuma |
| Staging | Cópia mascarada | Mesmo artefato de prod | Kubernetes staging | Quality gate técnico |
| Production | Dados reais | Artefato promovido | Kubernetes prod | Comitê + DPO |

**Fluxo de promoção:** commit -> validação de dados -> treino/avaliação -> quality gate -> build/scan -> deploy staging -> smoke test -> aprovação -> produção -> monitoramento.

### 3.5 Arquitetura macro

![Arquitetura macro — DataOps, MLOps e DevOps](figuras/arquitetura_macro.png)

As três raias se conectam por três contratos:

1. **Dados versionados:** DataOps entrega base + contrato + hash; MLOps não treina sem esse aceite.
2. **Artefato imutável:** MLOps entrega `.joblib` + identidade + threshold; DevOps não treina nem escolhe threshold.
3. **Telemetria:** DevOps entrega latência, erro e volume; MLOps usa esses sinais para decidir retreino.

### 3.6 Stack mínima vs. stack de produção

| Capacidade | Stack didática desta entrega | Stack recomendada em produção |
|---|---|---|
| Orquestração | Notebook + scripts | Airflow/Dagster |
| Tracking | JSONL local | MLflow/W&B |
| Registry | JSON local | MLflow Registry |
| Feature store | Módulo Python | Feast/Tecton |
| Serving | FastAPI + Docker | KServe/SageMaker/BentoML |
| Monitoramento | Prometheus + PSI manual | Evidently + Grafana + alertmanager |
| IaC | Terraform local | Terraform + Atlantis/ArgoCD |
| Segurança | KMS/IRSA/secrets | Vault + OPA + SAST/DAST |

A stack didática foi escolhida para ser **executável e auditável sem dependência de cloud**. Os contratos e artefatos são os mesmos de uma stack real; mudam as ferramentas.

### 3.7 Controles de segurança e privacidade

- **Minimização:** ID removido; atributos protegidos fora do modelo.
- **Criptografia:** KMS para S3, ECR e logs; TLS no trânsito.
- **Acesso:** IRSA (menor privilégio), NetworkPolicy, secrets fora do ConfigMap.
- **Imagem:** non-root, filesystem read-only, capabilities dropadas, scan Trivy.
- **Auditoria:** trilha JSONL, hashes, versionamento de dados e de modelo.
- **Continuidade:** rollout com `maxUnavailable: 0`, HPA, rollback por tag imutável.
- **LGPD:** base legal, finalidade, transparência, contestação e DPIA pendente.

---

## 4. Segregação: DevOps, MLOps e DataOps

### 4.1 Definições operacionais

- **DataOps:** práticas que garantem dados corretos, íntegros, versionados e disponíveis no prazo. Seu produto é o **dado confiável**.
- **MLOps:** práticas que garantem modelo útil, justo, reproduzível e monitorado. Seu produto é o **modelo governável**.
- **DevOps:** práticas que garantem plataforma confiável, segura e entregue de forma automatizada. Seu produto é o **serviço operável**.

### 4.2 Comparativo

| Dimensão | DataOps | MLOps | DevOps |
|---|---|---|---|
| Foco | Dados corretos e no prazo | Modelo útil, justo e rastreável | Plataforma confiável e segura |
| Artefatos | Contrato, base, splits, linhagem, feature store | Experimento, artefato, model card, registry, gates | Dockerfile, K8s, Terraform, CI/CD, dashboards |
| Ferramentas | Airflow, dbt, Great Expectations, DVC | MLflow, scikit-learn, Evidently, Feast | Git, Actions, Docker, K8s, Terraform, Prometheus |
| SLIs | Frescor, volume, nulos, schema, hash | AUC, PR AUC, Brier, PSI, DI/EO | Latência p95, erro 5xx, disponibilidade |
| Cadência | Diária/horária | Mensal ou por drift | Por commit/deploy |
| Dono | Engenharia de Dados | Decision Science + Plataforma de ML | Plataforma/SRE |
| Risco típico | Dado velho ou enviesado | Modelo degrada ou fica injusto | Indisponibilidade ou vazamento |

### 4.3 Matriz RACI

| Atividade | Eng. Dados | Decision Science | Plataforma/SRE | DPO | Comitê de Risco |
|---|---|---|---|---|---|
| Definir contrato de dados | R | C | I | I | A |
| Versionar base e splits | R | I | I | I | A |
| Treinar e avaliar modelo | C | R | I | I | A |
| Auditar fairness | I | R | I | C | A |
| Aprovar promoção | I | R | I | C | A |
| Empacotar imagem | I | C | A/R | I | I |
| Deploy e rollback | I | C | A/R | I | I |
| Monitorar drift | C | R | C | I | A |
| Incidente de qualidade do modelo (AUC, drift, fairness) | C | R | C | I | A |
| Incidente de disponibilidade da API (5xx, latência) | I | C | A/R | I | I |

Regra do RACI: **exatamente um "A" por atividade**; "A/R" indica que a mesma área executa e responde (não há Comitê na decisão técnica de empacotar ou fazer rollback). Na V3, "Empacotar imagem" e "Deploy" não tinham nenhum "A", e "Incidente de modelo" tinha dois "R" — o que na prática significa que ninguém sabe quem está de plantão. O notebook (etapa 9.2) agora falha se alguma linha tiver zero ou mais de um "A".

### 4.4 Handoffs

| De | Para | Evidência | Regra de ouro |
|---|---|---|---|
| DataOps | MLOps | Base + contrato + hash + dicionário | Sem base válida, não há treino. |
| MLOps | DevOps | `.joblib` + identidade + threshold + gates | DevOps não treina nem escolhe threshold. |
| DevOps | MLOps | Latência, erro, volume | SLO de serving alimenta decisão de retreino. |
| MLOps | Risco/DPO | Model card + fairness + limitações | Aprovação não é automática. |
| Risco/DPO | MLOps | Restrições e exigências de explicação | Restrição vira requisito testável. |

### 4.5 Anti-padrões evitados

| Anti-padrão | Consequência | Controle |
|---|---|---|
| Cientista faz deploy manual | Deploy sem rastro | Promoção via CI/CD com imagem imutável |
| DevOps escolhe threshold | Decisão de negócio na operação | Threshold em MLOps, aprovado por Risco |
| CSV sem contrato | Schema quebrado no treino | Quality gate de dados bloqueia |
| Modelo sem model card | Auditoria não reconstrói decisão | Identidade e card obrigatórios no gate |
| Monitorar só latência | Modelo degrada sem ninguém ver | PSI, AUC, DI/EO e taxa de seleção |

### 4.6 Fronteiras de decisão

- **Quem define o threshold?** MLOps, com aprovação de Risco. DevOps apenas configura o valor versionado.
- **Quem investiga drift?** MLOps, com apoio de DataOps para causa-raiz nos dados.
- **Quem bloqueia um deploy?** Dois gates independentes, com donos diferentes: o quality gate de modelo (MLOps: métricas, fairness, calibração) e o scan de vulnerabilidades da imagem (DevOps: Trivy). Nenhum dos dois pode ser dispensado pelo outro.
- **Quem aprova uso em produção?** Comitê de Risco e DPO; MLOps e DevOps executam.
- **Quem é o dono do incidente?** O dono da trilha afetada; SRE coordena se houver indisponibilidade.

### 4.7 Quem emite cada métrica (fronteira entre as trilhas)

| Métrica / alerta | Quem **produz** o dado | Quem **responde** ao alerta | Como chega ao Prometheus |
|---|---|---|---|
| Latência, 5xx, disponibilidade (`ApiLatenciaAlta`, `ApiTaxaErroAlta`, `ApiIndisponivel`) | DevOps (middleware da API) | Plataforma/SRE | Scrape direto de `/metrics` |
| AUC, PSI, DI/EO, taxa de seleção (`QuedaAUC`, `DriftSignificativo`, `FairnessDegradada`) | MLOps (`exportar_metricas_modelo.py`, a partir de `metricas.json`, `drift_report.json`, `fairness_resumo.json`) | Decision Science | Pushgateway |
| Frescor, volume, nulos (`DadosDesatualizados`, `VolumeAnomalo`) | DataOps (`exportar_metricas_modelo.py`, a partir do manifesto da base) | Engenharia de Dados | Pushgateway |

Quando um alerta de MLOps é causado por dado (drift por mudança de fonte), a investigação é **de DataOps**, mas a decisão de retreinar continua **de MLOps**; quando o serviço cai por causa de um modelo mal empacotado, o incidente é **de DevOps**, e o modelo só volta a ser mudado por MLOps. Esses dois cruzamentos são os únicos em que as trilhas se tocam, e ambos passam por um artefato versionado, nunca por acesso direto.

### 4.8 Diagrama de segregação

![Segregação DevOps, MLOps e DataOps](figuras/segregacao_ops.png)

---

## 5. Governança, risco e compliance

### 5.1 Classificação de risco

**Risco alto.** Justificativa: decisão de crédito com impacto financeiro direto, uso de dados pessoais e potencial de exclusão social. Consequências de erro: perda financeira (FN) e custo operacional/experiência (FP).

### 5.2 Fairness

Atributos protegidos **não são features** do modelo. Eles são coletados e usados apenas na auditoria. Ainda assim, há disparidade residual:

| Atributo | DI | EO | Status | Leitura |
|---|---|---|---|---|
| Sexo | 0,810 | 0,002 | OK | Próximo do piso de 0,80; monitorar. |
| Faixa de idade | 0,796 | 0,155 | ATENÇÃO | EO acima de 0,10; revisar grupo 50+. |
| Escolaridade | 0,723 | 0,060 | ATENÇÃO | Disparidade residual relevante; ver análise abaixo. |
| Estado civil | 0,992 | 0,015 | OK | Sem disparidade relevante (incluído na V4). |
| **Agregado** | **0,723** | **0,155** | **ATENÇÃO** | Uso restrito a revisão humana. |

**Como ler DI e EO em crédito.** O DI mede paridade demográfica (taxas de seleção) e mistura viés do modelo com diferenças reais de inadimplência entre grupos; o EO compara a captura de inadimplentes reais (TPR) e é a métrica mais defensável para risco de crédito. Por isso o gate bloqueia em **DI >= 0,65 e EO <= 0,20** e a regra dos 4/5 (0,80) funciona como **alerta**, não como bloqueio.

**Análise por escolaridade (etapa 4.16 do notebook).**

| Grupo | n | Taxa-base de inadimplência | Taxa de seleção | Seleção / taxa-base |
|---|---|---|---|---|
| Ensino médio | 1,014 | 26.7% | 30.0% | 1,12 |
| Universidade | 2,722 | 23.7% | 26.8% | 1,13 |
| Pós-graduação | 2,160 | 18.5% | 21.7% | 1,17 |

O modelo seleciona cada grupo em proporção semelhante à sua taxa-base real (razão entre 1,13 e 1,17): a disparidade de seleção acompanha, em grande parte, diferenças reais de risco — o que **não** a torna aceitável sem revisão (escolaridade pode ser proxy de renda), mas muda o diagnóstico de "o modelo penaliza um grupo" para "o dado reflete desigualdade". O grupo "Outros" (n=97) fica fora das métricas por amostra insuficiente.

**Incerteza.** O DI de escolaridade no holdout tem IC95% por bootstrap de **[0,638; 0,817]**: o limite inferior encosta no piso de 0,65. Na validação o mesmo cálculo deu 0,639 (abaixo do piso). Conclusão: o gate passa no holdout, mas **não há folga estatística**, e é por isso que a promoção é restrita e o DI entra no monitoramento mensal.

**Mitigação testada: *reweighing* (Kamiran & Calders).** Treinado no treino, comparado na validação (o teste não foi usado para escolher): DI de escolaridade 0,639 → 0,650 (ganho de 0,011), com perda de AUC de 0,0017. O critério de adoção era DI >= 0,80 sem perder mais de 0,005 de AUC: **não foi atingido; a mitigação não foi adotada**. Resultado negativo registrado em `artefatos/mitigacao_fairness.json`.

**Próximos passos (ordenados por custo/benefício):**

1. Obter renda e região (proxies reais da disparidade) e reavaliar.
2. Restrição de fairness no treino (ex.: *equalized odds* pós-processado), com parecer jurídico.
3. Thresholds específicos por grupo — **somente** com jurídico (pode ser ilegal em algumas jurisdições).
4. Explicabilidade local (SHAP/LIME) e qualidade da justificativa ao cliente.
5. Revisão com DPO e comitê antes de qualquer decisão automatizada.

### 5.3 Humano no loop

- O score é **apoio**, não decisão final.
- A fila de revisão é priorizada; o analista registra o motivo da decisão.
- O cliente tem canal de contestação e explicação (LGPD, art. 20).
- O modelo não é usado para negativa automática.

### 5.4 Transparência e documentação

- **Model card:** uso, métricas, fairness, limitações e recomendações.
- **Datasheet:** origem, composição, pré-processamento e usos não recomendados.
- **Identidade:** fonte de verdade legível por máquina.
- **Trilha de auditoria:** 39 eventos com timestamp, entradas, saídas e status.

### 5.5 Aprovações e segregação de funções

| Etapa | Executa | Aprova |
|---|---|---|
| Contrato de dados | Eng. de Dados | Comitê de Risco (A) |
| Treino e avaliação | Decision Science | Comitê de Risco (A) |
| Fairness | Decision Science | DPO (C) |
| Build e scan | Plataforma/SRE | — |
| Deploy staging | Plataforma/SRE | Quality gate |
| Produção | Plataforma/SRE | Comitê + DPO |

---

## 6. Operação e runbook

### 6.1 SLOs e alertas

| Alerta | Condição | Severidade | Primeira ação |
|---|---|---|---|
| `ApiLatenciaAlta` | p95 > 200 ms por 10 min | Warning | Ver HPA, CPU, dependências. |
| `ApiTaxaErroAlta` | 5xx > 2% por 5 min | Critical | Rollback se causa for o deploy. |
| `ApiIndisponivel` | `up == 0` por 2 min | Critical | Acionar SRE; verificar pods. |
| `DriftSignificativo` | PSI > 0,25 | Warning | Investigar feature; avaliar retreino. |
| `AUCEmAlerta` | 0,75 <= AUC < 0,76 por 1 h | Warning | Antecipar retreino (`scripts/retreinar_modelo.py`). |
| `QuedaAUC` | AUC < 0,75 | Critical | Rollback e incidente. |
| `FairnessAbaixoRegra45` | 0,65 <= DI < 0,80 | Info | Estado conhecido: manter uso restrito; acompanhar mitigação. |
| `FairnessDegradada` | DI < 0,65 | Critical | Suspender uso ampliado. |
| `DadosDesatualizados` | frescor > 36 h | Critical | Acionar DataOps; bloquear scoring. |
| `VolumeAnomalo` | variação > 20% vs. dia anterior | Warning | Verificar fonte e pipeline. |

As métricas dos alertas de modelo e de dados são publicadas por `scripts/exportar_metricas_modelo.py` (via Pushgateway); a API de serving só emite métricas de serviço. Sem esse job, os alertas de MLOps/DataOps não teriam dados — por isso ele faz parte do CI.

### 6.2 Procedimento de rollback

1. Confirmar que o incidente começou após o deploy (correlação temporal).
2. Identificar a tag imutável anterior no registry/ECR.
3. `kubectl rollout undo deployment/creditflow-pd-api -n creditflow`.
4. Validar `/health`, `/ready` e `/model-info` (versão anterior).
5. Registrar incidente, causa-raiz e ação corretiva.
6. Se o problema for de dados, bloquear a ingestão e não apenas o modelo.

### 6.3 Procedimento de retreino

1. Abrir ticket com gatilho (PSI, AUC, fairness ou política).
2. Congelar a versão em produção e registrar o baseline.
3. Rodar `python scripts/retreinar_modelo.py --gatilho <psi|auc|fairness|politica|custo|periodico> --justificativa "..."` (mesmo pipeline e hiperparâmetros do notebook, threshold pela capacidade na validação, avaliação única no teste).
4. O gate compara candidato vs. produção (não regressão de AUC/Brier, taxa de seleção em 25% ± 2 p.p., fairness em todos os atributos — §2.8).
5. Executar quality gate; se aprovado, promover para staging.
6. Smoke test, aprovação humana e deploy canário.
7. Monitorar 7 dias; manter rollback disponível.

### 6.4 Severidade de incidentes

| Severidade | Exemplo | Prazo de resposta | Comunicação |
|---|---|---|---|
| SEV-1 | API indisponível ou decisões em massa erradas | 15 min | Comitê, DPO, diretoria |
| SEV-2 | AUC abaixo do contrato ou fairness crítica | 1 h | Comitê, DPO |
| SEV-3 | Drift alto sem queda de performance | 1 dia | Squad e Risco |
| SEV-4 | Alerta de volume/frescor | 1 dia | DataOps |

---

## 7. Evidências do experimento

### 7.1 Base e splits

| Item | Valor |
|---|---|
| Registros originais | 30.000 |
| Duplicatas exatas removidas | 35 |
| Registros analíticos | 29.965 |
| Taxa de inadimplência | 22,13% |
| Treino / validação / teste | 17.979 / 5.993 / 5.993 |
| Atributos protegidos | sexo, escolaridade, estado civil, idade (fora do modelo) |

### 7.2 Comparação de modelos

| Modelo | ROC AUC | PR AUC | Brier | Recall | Precisão | Custo/cliente |
|---|---|---|---|---|---|---|
| Baseline logístico | 0,7571 | 0,5243 | 0,1404 | 0,5633 | 0,4940 | R$ 115,76 |
| Candidato HGB | **0,7827** | **0,5536** | **0,1350** | **0,5709** | **0,4990** | **R$ 113,97** |

Todos os números são do holdout, no mesmo threshold (0,2753). *Correção da V3:* o custo do baseline estava como R$ 115,54, valor que não correspondia à própria matriz de confusão (579 FN e 765 FP resultam em R$ 115,76).

Validação cruzada do candidato (5-fold no treino): AUC 0,7738 ± 0,0088; PR AUC 0,5424 ± 0,0146; Brier 0,1371.

### 7.3 Métricas no holdout

| Métrica | Valor |
|---|---|
| ROC AUC | 0,7827 |
| PR AUC | 0,5536 |
| KS | 0,4322 |
| Brier | 0,1350 |
| Log loss | 0,4298 |
| Acurácia | 0,7782 |
| Precisão | 0,4990 |
| Recall | 0,5709 |
| F1 | 0,5325 |
| Taxa de seleção | 25,31% |
| Matriz de confusão | TN 3.907; FP 760; FN 569; TP 757 |

![Curvas ROC, precision-recall e calibração](figuras/curvas_modelo.png)

![Matriz de confusão, lift e distribuição de scores](figuras/matriz_lift.png)

### 7.4 Threshold e custo

| Item | Valor |
|---|---|
| Capacidade operacional | 25% |
| Threshold operacional | 0,2753 |
| Taxa de seleção na validação | 25,01% |
| Custo no threshold operacional | R$ 114,09/cliente |
| Custo mínimo teórico | R$ 96,92/cliente (threshold 0,12) |
| Custo de aprovar todos | R$ 221,26/cliente |
| Custo de negar todos | R$ 116,81/cliente |

O threshold de custo mínimo (0,12) exigiria revisar muito mais clientes do que a capacidade operacional. A escolha por capacidade é uma decisão de negócio explícita, não uma falha do modelo.

![Curva de custo por threshold](figuras/threshold_custo.png)

### 7.5 Impacto de negócio (simulação)

| Indicador | Valor |
|---|---|
| Clientes na fila de revisão | 1.517 (25,31%) |
| Inadimplentes capturados | 757 de 1.326 |
| Taxa de captura | 57,09% |
| Precisão da fila | 49,90% |
| Custo médio com modelo | R$ 113,97 |
| Custo médio aprovando todos | R$ 221,26 |
| Economia por cliente | R$ 107,29 |
| Economia extrapolada (100 mil clientes) | R$ 10,73 milhões |
| Custo médio com baseline logístico (mesmo threshold) | R$ 115,76 |
| **Economia incremental do HGB vs. baseline** | **R$ 1,79 por cliente (R$ 179 mil em 100 mil)** |
| Economia vs. negar todos | R$ 2,84 por cliente |

**Premissas:** FN R$ 1.000; FP R$ 150; carteira de 100 mil clientes; comportamento semelhante ao holdout; revisão humana evita 100% da perda dos inadimplentes sinalizados (premissa otimista). A base UCI está em NT$ (Taiwan) e **não foi convertida**: só as contagens de erro vêm da base; os custos unitários são premissas da CrediFlow Pay em R$. Não é uma projeção contábil.

A economia contra "aprovar todos" (R$ 107,29) infla o valor do algoritmo; contra "negar todos" é de R$ 2,84 e contra o baseline logístico, R$ 1,79. A leitura correta: **qualquer modelo de priorização gera a maior parte do ganho; o HGB agrega um ganho modesto e a justificativa para a maior complexidade deve ser pesada contra o custo operacional de mantê-lo**.

### 7.6 Fairness

![Taxa de seleção por grupo](figuras/fairness.png)

| Atributo | Grupo | n | Taxa de seleção | TPR | Status |
|---|---|---|---|---|---|
| Sexo | Feminino | 3,607 | 23.1% | 57.2% | OK |
| Sexo | Masculino | 2,386 | 28.6% | 57.0% | OK |
| Idade | 21-29 | 1,925 | 27.9% | 61.6% | ATENÇÃO |
| Idade | 30-39 | 2,227 | 22.9% | 55.3% | ATENÇÃO |
| Idade | 40-49 | 1,307 | 24.1% | 50.5% | ATENÇÃO |
| Idade | 50+ | 534 | 28.8% | 65.9% | ATENÇÃO |
| Escolaridade | Ensino médio | 1,014 | 30.0% | 59.8% | ATENÇÃO |
| Escolaridade | Pós-graduação | 2,160 | 21.7% | 53.8% | ATENÇÃO |
| Escolaridade | Universidade | 2,722 | 26.8% | 58.4% | ATENÇÃO |
| Estado civil | Casado | 2,770 | 25.3% | 56.7% | OK |
| Estado civil | Solteiro | 3,152 | 25.5% | 58.3% | OK |

Grupos com n < 200 (escolaridade "Outros", n=97; estado civil "Outros", n=71) ficam fora de DI/EO por amostra insuficiente. *Correção da V3:* a tabela por grupo da V3 vinha de uma execução anterior e não reproduzia o próprio DI (ex.: sexo 22,4%/26,8% daria DI 0,836, não 0,810); esta tabela é gerada do `fairness_report.csv` da execução atual.

**Leitura:** o modelo é equilibrado por sexo e por estado civil, mas seleciona proporcionalmente mais clientes de ensino médio e das faixas 21–29 e 50+. A disparidade por escolaridade (DI 0,723) é o principal achado de governança e a de faixa etária (EO 0,155, com TPR de 50,5% na faixa 40–49 contra 65,9% na 50+) é o segundo.

### 7.7 Drift e degradação

![PSI por feature: lote estável vs. drift simulado](figuras/drift_psi.png)

| Cenário | PSI máximo | Features críticas | Status |
|---|---|---|---|
| Teste estável | 0,0039 | nenhuma | ESTÁVEL |
| Choque simulado | 2,5885 | idade, limite_credito | CRÍTICO |

O cenário simulado reduz limite em 30%, envelhece a população em 7 anos, aumenta atraso em 25% dos clientes e eleva a fatura em 25%. O PSI detecta o choque imediatamente; a AUC cai de forma moderada, mas o recall e a taxa de seleção mudam — por isso o monitoramento não pode olhar apenas AUC.

![Degradação de performance sob drift crescente](figuras/degradacao_performance.png)

### 7.8 Latência

| Medida | Valor |
|---|---|
| Modelo — p50 | 5,93 ms |
| Modelo — p95 | 6,28 ms |
| Modelo — p99 | 6,58 ms |
| API HTTP — p95 (smoke test, 5 requisições) | 24,10 ms |

Ambiente de medição: Linux, 2 vCPU, execução local, sem concorrência; as medições da V3 (Windows) davam p95 de ~47 ms — a diferença é de ambiente, não de modelo, e é por isso que o gate usa folga de uma ordem de grandeza (200 ms) e o teste de carga está no roadmap.

### 7.9 Quality gate

| Gate | Resultado |
|---|---|
| ROC AUC >= 0,75 | PASS (0,7827) |
| PR AUC >= 0,50 | PASS (0,5536) |
| Recall >= 0,50 | PASS (0,5709) |
| Brier <= 0,18 | PASS (0,1350) |
| DI >= 0,65 | PASS (0,7227) |
| EO <= 0,20 | PASS (0,1546) |
| PSI estável <= 0,10 | PASS (0,0039) |
| Latência p95 <= 200 ms | PASS (6,28) |
| Hash do artefato | PASS |
| Documentação presente | PASS |

**Resultado:** APROVADO; stage `producao_restrita`.

**Alertas não bloqueantes registrados no `quality_gate.json`:** faixa_idade DI 0,796 (< 0,80) e EO 0,155 (> 0,10); escolaridade DI 0,723 (< 0,80). Calibração: ECE 0,0120 (<= 0,02).

### 7.10 Trilha de auditoria

O arquivo `artefatos/trilha_auditoria.jsonl` contém 39 eventos. Cada linha tem:

```json
{
  "timestamp_utc": "2026-12-03T00:37:24.114850+00:00",
  "etapa": "4.8",
  "acao": "refit_e_persistencia",
  "status": "OK",
  "entradas": {
    "linhas_treino_val": 23972
  },
  "saidas": {
    "hash_modelo": "18591b..."
  },
  "detalhe": "Modelo final ajustado em treino+validação; teste permanece intocado.",
  "execucao_id": "exec-20261203T003716Z-0cb513"
}
```

**Rotação por execução.** Cada execução completa do notebook cria um `execucao_id` único (UTC + sufixo aleatório) e uma trilha própria. Antes de iniciar, a trilha da execução anterior é movida para `artefatos/historico/` com carimbo de tempo — nada é apagado. Assim, o arquivo `trilha_auditoria.jsonl` corresponde exatamente à execução aberta no notebook, enquanto o histórico permanece disponível para auditoria. O campo `eventos_de_auditoria` em `resumo_execucao.json` é consolidado depois do último evento, portanto bate exatamente com o número de linhas do JSONL (39) — conferido por `tests/test_consistencia.py`. Retreino e monitoramento gravam em trilhas **próprias** (`trilha_retreino.jsonl`, `trilha_monitoramento.jsonl`): na V3 o retreino anexava linhas à trilha do notebook e quebrava essa contagem.

---

## 8. Reprodutibilidade e auditoria

### 8.1 Comandos

```bash
# Ambiente (Python 3.13; versões fixadas)
pip install -r requirements.txt

# Preparar a base (idempotente)
python scripts/preparar_base.py

# Executar o notebook inteiro
jupyter nbconvert --to notebook --execute --inplace notebook/MLOps_Model_Identity.ipynb

# Quality gates
python scripts/validar_dados.py
python scripts/verificar_quality_gate.py

# Retreino com gate de não regressão (não promove)
python scripts/retreinar_modelo.py --gatilho periodico --justificativa "Revisão periódica"

# Métricas de modelo/dados para o Prometheus
python scripts/exportar_metricas_modelo.py

# Testes (unidade, API, retreino e consistência dos artefatos)
python -m unittest discover -s tests -v

# Stack local (defina GRAFANA_ADMIN_PASSWORD no .env)
cp .env.example .env
docker compose --env-file .env -f infra/docker-compose.yml up --build
```

### 8.2 O que um auditor deve conferir

1. O hash da base em `bases/manifesto_base.json` confere com o CSV.
2. O hash do modelo em `artefatos/model_identity.json` confere com o `.joblib`.
3. As métricas em `artefatos/metricas.json` batem com o holdout.
4. O threshold em `artefatos/threshold.json` é o usado pela API.
5. O registry aponta para o mesmo hash do artefato servido.
6. O quality gate foi aprovado com os limites do contrato.
7. A trilha de auditoria tem eventos para todas as etapas.
8. As aprovações estão marcadas como simuladas quando for o caso.
9. A anotação `mlops/artifact-sha256` do `deployment.yaml` é igual ao hash do artefato.
10. O hash e as métricas desta documentação batem com `model_identity.json` (os testes automatizados conferem 1–9).

Hashes de arquivos de texto dependem do fim de linha: o repositório fixa LF (`.gitattributes`) e os scripts gravam CSV com `\n`, para que o SHA-256 seja idêntico em Windows, Linux e macOS.

### 8.3 Falha real detectada e corrigida

Na primeira execução, a API não conseguiu carregar o artefato:

```text
AttributeError: Can't get attribute 'criar_features' on <module '__main__'>
```

**Causa:** a função de feature engineering foi definida no notebook e o `joblib` gravou a referência `__main__.criar_features`.  
**Correção:** a função foi movida para `infra/app/features.py`, importada pelo notebook e empacotada na imagem. O artefato passou a referenciar `app.features.criar_features`, que a API consegue importar.  
**Lição:** um modelo não é só o binário; é o binário + código de transformação + ambiente + contrato. Esse é exatamente o tipo de dívida técnica que MLOps precisa prevenir.

### 8.3.1 Segunda falha real: o retreino da V3

Na revisão da V3 encontramos um defeito no `scripts/retreinar_modelo.py` — mais grave que o do `__main__`, porque o gate **aprovou**:

| Defeito (V3) | Efeito | Correção (V4) |
|---|---|---|
| `np.quantile(y_prob, 0.25)` no lugar do quantil 0,75 | Threshold 0,097; 75,6% da carteira sinalizada (recall 0,94, precisão 0,27, acurácia 0,44) | `threshold_por_capacidade()`; teste `test_capacidade_25_usa_quantil_075` |
| Threshold calculado **no teste** | Vazamento do holdout na decisão | Threshold na validação; teste avaliado uma única vez |
| Fairness aprovada se **algum** atributo passasse (`any`) | Gate sem poder de bloqueio | Todos os atributos; teste `test_fairness_exige_todos_os_atributos` |
| Critérios só de piso (recall >= 0,5) | AUC/Brier piores que a produção passavam | Não regressão vs. produção e taxa de seleção em 25% ± 2 p.p. |
| Hiperparâmetros e pipeline diferentes do notebook (calibração isotônica, `max_depth=6`) | O "retreino" não reproduzia o modelo de produção | Mesmo pipeline e hiperparâmetros; teste de igualdade com o notebook |
| `from features import ...` | Pickle referenciando `features.criar_features`, não carregável pela API | `from app.features import ...` |
| Anexava à `trilha_auditoria.jsonl` | Contagem de eventos do notebook deixava de bater | Trilhas separadas por processo |
| Candidato não registrado em nenhum documento | Artefato órfão | Registro em `registro_modelos.json` e §2.2 |

### 8.4 Estrutura da entrega

```text
V4/
├── DOCUMENTACAO.md
├── README.md
├── requirements.txt            # ambiente fixado (scikit-learn 1.7.2)
├── .env.example  .gitignore  .gitattributes
├── Relatorio_MLOps_Model_Identity.pdf
├── notebook/
│   └── MLOps_Model_Identity.ipynb
├── bases/
│   ├── credit_default_uci.csv  dicionario_dados.csv  manifesto_base.json
│   ├── base_monitoramento.csv
│   ├── raw/
│   └── splits/
├── artefatos/
│   ├── model_identity.json  model_card.md  datasheet.md
│   ├── metricas.json  threshold.json  calibracao.json
│   ├── fairness_resumo.json  fairness_report.csv  mitigacao_fairness.json
│   ├── drift_report.json  degradacao_performance.csv  impacto_negocio.json
│   ├── quality_gate.json  quality_gate_ci.json  quality_gate_retreino.json
│   ├── registro_modelos.json  experimentos.jsonl  trilha_auditoria.jsonl
│   ├── trilha_retreino.jsonl  metricas_modelo.prom  api_smoke_test.json
│   ├── historico/                # trilhas/experimentos de execuções anteriores
│   ├── modelo_pd.joblib  modelo_baseline.joblib
├── figuras/
├── infra/
│   ├── app/  k8s/  monitoring/  terraform/
│   ├── Dockerfile  docker-compose.yml  requirements.txt
├── scripts/
│   ├── preparar_base.py  validar_dados.py  verificar_quality_gate.py
│   ├── retreinar_modelo.py  monitorar_drift.py  exportar_metricas_modelo.py
│   └── gerar_relatorio_pdf.py
├── tests/
│   ├── test_features.py  test_api.py  test_retreino.py  test_consistencia.py
├── docs/
│   └── runbook.md
└── .github/workflows/
```

---

### 8.5 Histórico de revisões (V3 → V4)

| # | Achado na V3 | Arquivo | Correção na V4 |
|---|---|---|---|
| 1 | Retreino com quantil errado, gate frouxo e fairness "any" | `scripts/retreinar_modelo.py` | Reescrito + 9 testes (§8.3.1) |
| 2 | Retreino não documentado nem registrado | `registro_modelos.json`, docs | Registro de retreinos, §2.2 e §2.8 |
| 3 | Hiperparâmetros fora de todos os documentos | `model_card.md`, `model_identity.json` | §2.1.1 e model card gerado da identidade |
| 4 | "Probabilidade calibrada" sem medição | model card, identidade | ECE medido (§2.1.2); texto ajustado |
| 5 | Sem critérios de descontinuação no model card | `model_card.md` | Seção 9 do card e §2.8 |
| 6 | Alerta de AUC (0,78) acima do AUC real do modelo | §2.7 | 0,76 (alerta) / 0,75 (crítico), justificado |
| 7 | Gates de fairness sem leitura crítica | §5.2 | Taxa-base, bootstrap, reweighing testado e registrado |
| 8 | Estado civil não auditado; "três atributos" | notebook 4.13 | Quatro atributos |
| 9 | Tabela de fairness por grupo inconsistente com o DI | §7.6 | Gerada do CSV da execução |
| 10 | Custo do baseline incorreto; comparação só com "aprovar todos" | §7.2, §7.5 | Corrigido; ganho vs. baseline e NT$ vs. R$ explicitados |
| 11 | Hash do artefato no K8s como `SUBSTITUIR_...`; ARN fictício | `deployment.yaml` | Hash real, ServiceAccount, kustomize |
| 12 | Grafana `admin/admin`; sem Pushgateway no compose | `docker-compose.yml` | `.env`; Pushgateway; exportador de métricas |
| 13 | Job de produção só com `echo`; sem testes no CI | workflow | Deploy real com rollback; `unittest`, retreino e exportador no CI |
| 14 | RACI sem "A" e com dois "R" | §4.3, notebook 9.2 | Um "A" por linha, verificado por `assert` |
| 15 | Resíduos `V0/`; acentos ausentes; CRLF vs. LF | docs, Dockerfile | Corrigidos; `.gitattributes` e `lineterminator` |
| 16 | Sem `requirements.txt` fixado (pickle depende de versão) | raiz | `requirements.txt`; usado no CI |
| 17 | Alertas dependiam de métricas que ninguém emitia | `prometheus-rules.yml` | `exportar_metricas_modelo.py` (§4.7) |

## 9. Limitações e roadmap

### 9.1 Limitações conscientes

- Base histórica de 2005, de Taiwan; não representa a população atual da CrediFlow Pay.
- Split aleatório por ausência de data individual; produção exige validação temporal.
- Matriz de custos é premissa, não contabilidade.
- Fairness medida em quatro atributos (sexo, idade, escolaridade, estado civil); renda e região não estavam disponíveis. O DI de escolaridade tem IC95% de [0,638; 0,817], sem folga estatística sobre o piso.
- Sem busca de hiperparâmetros: configuração única, não otimizada.
- Os custos unitários são premissas em R$; a base está em NT$ e não foi convertida.
- Aprovação humana e de privacidade simuladas.
- Sem explicabilidade local por cliente (SHAP/LIME) nesta versão.
- Sem teste de carga e caos; latência medida em ambiente local.

### 9.2 Roadmap

| Prioridade | Ação | Dono | Critério de conclusão |
|---|---|---|---|
| P0 | DPIA e base legal | DPO/Jurídico | Parecer aprovado |
| P0 | Explicabilidade local | Decision Science | SHAP por cliente + template de justificativa |
| P1 | Validação out-of-time | Decision Science | AUC estável em janela temporal |
| P1 | Mitigação de fairness por escolaridade (reweighing já testado e descartado) | Decision Science + Risco | DI >= 0,80 com renda/região ou restrição de fairness, sem perda de AUC > 0,005 |
| P1 | Teste de carga e caos | SRE | p95 <= 200 ms em 10x |
| P2 | Feature store real | Eng. Dados | Online/offline com point-in-time correto |
| P2 | Registry integrado ao MLflow | MLOps | Promoção automatizada com aprovação |
| P2 | Monitoramento de dados em tempo real | DataOps | Alertas de frescor e schema |

---

## 10. Referências

- UCI Machine Learning Repository. *Default of Credit Card Clients* (ID 350).
- Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems*. NeurIPS.
- Breck, E. et al. (2017). *The ML Test Score*. IEEE Big Data.
- Mitchell, M. et al. (2019). *Model Cards for Model Reporting*. FAT*.
- Gebru, T. et al. (2021). *Datasheets for Datasets*. Communications of the ACM.
- Niculescu-Mizil, A.; Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning*. ICML.
- Brasil. Lei nº 13.709/2018 (LGPD), art. 20.
- Banco Central do Brasil. Resolução CMN nº 4.966/2021; Resolução BCB nº 4.658/2018.
- MLflow Documentation. *Tracking* e *Model Registry*.
- Google Cloud. *MLOps: Continuous delivery and automation pipelines in machine learning*.

---

## Apêndice A — Diagramas Mermaid (fonte editável)

```mermaid
flowchart LR
    subgraph DO[DataOps]
        A[Fontes] --> B[Ingestão]
        B --> C[Contrato e qualidade]
        C --> D[Lakehouse]
        D --> E[Feature Store]
    end
    subgraph MO[MLOps]
        F[Experimentos] --> G[Avaliação e fairness]
        G --> H[Registry]
        H --> I[Serving]
        I --> J[Monitoramento]
        J -. retreino .-> F
    end
    subgraph VO[DevOps]
        K[Git] --> L[CI: testes e scan]
        L --> M[Build imutável]
        M --> N[Deploy K8s]
        N --> O[Observabilidade]
    end
    D --> F
    H --> N
    O -. telemetria .-> J
```

```mermaid
flowchart TB
    P[Pedido de crédito] --> Q[API de scoring]
    Q --> R{Probabilidade >= threshold?}
    R -- Não --> S[Fluxo normal]
    R -- Sim --> T[Fila de revisão humana]
    T --> U[Decisão fundamentada]
    U --> V[Registro e contestação]
    Q -. log .-> W[Monitoramento de drift/fairness]
```

## Apêndice B — Glossário

| Termo | Definição |
|---|---|
| **PSI** | Population Stability Index; mede mudança de distribuição. |
| **DI** | Disparate Impact; razão entre a menor e a maior taxa de seleção. |
| **EO** | Equal Opportunity; diferença de TPR entre grupos. |
| **Brier** | Erro quadrático médio da probabilidade prevista. |
| **KS** | Kolmogorov-Smirnov; separação máxima entre classes. |
| **Quality gate** | Conjunto de critérios que bloqueia a promoção. |
| **Model card** | Documento de uso, métricas, fairness e limitações. |
| **Datasheet** | Documento de origem, composição e uso dos dados. |
| **IRSA** | IAM Roles for Service Accounts (AWS/EKS). |
| **HPA** | Horizontal Pod Autoscaler. |
| **SLO** | Service Level Objective. |
