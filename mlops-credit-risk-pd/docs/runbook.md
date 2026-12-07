# Runbook operacional — CrediFlow PD 30d

Este runbook descreve como operar o modelo `creditflow-pd` v1.0.0 em
`producao_restrita`. Ele é referenciado pelos alertas do Prometheus
(`infra/monitoring/prometheus-rules.yml`) e assume a separação de trilhas:
**DataOps** cuida do dado, **MLOps** cuida do modelo e **DevOps** cuida da
plataforma.

> **Escopo acadêmico.** Os nomes de pessoas, canais e provedores são fictícios.
> As aprovações de comitê e DPO são simuladas e não substituem parecer real.

## 1. Papéis e escalonamento

| Papel | Responsabilidade | Quando acionar |
|---|---|---|
| Plantão de plataforma (SRE) | Disponibilidade, latência, deploy e rollback | Alertas de DevOps |
| Decision Science (MLOps) | Métricas, drift, fairness e retreino | Alertas de modelo |
| Engenharia de Dados (DataOps) | Frescor, volume, nulos e linhagem | Alertas de dados |
| Comitê de Risco | Aprovar promoção, rollback e exceções | Incidentes SEV-1/SEV-2 e mudança de versão |
| DPO / Privacidade | Avaliar impacto a titulares e base legal | Vazamento, uso indevido ou mudança de finalidade |

**Severidade e prazo de resposta**

| Severidade | Exemplo | Primeira resposta | Comunicação |
|---|---|---|---|
| SEV-1 | API indisponível ou decisões em massa erradas | 15 min | Comitê, DPO, diretoria |
| SEV-2 | AUC abaixo do contrato ou fairness crítica | 1 h | Comitê, DPO |
| SEV-3 | Drift alto sem queda de performance | 1 dia | Squad e Risco |
| SEV-4 | Alerta de volume/frescor | 1 dia | DataOps |

## 2. Sinais de ouro e dashboards

- **Latência:** p50, p95 e p99 do modelo e da API HTTP.
- **Tráfego:** requisições por segundo e taxa de seleção para revisão.
- **Erros:** proporção de 5xx e falhas de validação (422).
- **Saturação:** CPU/memória dos pods e fila de revisão humana.
- **Modelo:** AUC, PR AUC, PSI, DI (fairness) e Brier.
- **Dados:** frescor, volume e proporção de nulos.

As métricas de **modelo e de dados** (AUC, PSI, DI/EO, frescor) não vêm da API: são publicadas por `python scripts/exportar_metricas_modelo.py` (Pushgateway). Se esses alertas ficarem mudos, verifique primeiro se o job rodou.

Dashboards locais: Prometheus em `http://localhost:9090` e Grafana em
`http://localhost:3000` (stack de `infra/docker-compose.yml`).

## 3. Tabela rápida de alertas

| Alerta | Domínio | Ação imediata | Seção |
|---|---|---|---|
| `ApiLatenciaAlta` | DevOps | Verificar saturação e dependências; escalar se necessário | [Latência](#latencia) |
| `ApiTaxaErroAlta` | DevOps | Ver logs, rollback se erro persistir | [Erros](#erro) |
| `ApiIndisponivel` | DevOps | Verificar pods, readiness e último deploy | [Indisponibilidade](#indisponivel) |
| `DriftSignificativo` | MLOps | Investigar features críticas e agendar retreino | [Drift](#drift) |
| `AUCEmAlerta` | MLOps | AUC entre 0,75 e 0,76: antecipar retreino | [Queda de AUC](#auc) |
| `QuedaAUC` | MLOps | Rollback para versão anterior e abrir incidente | [Queda de AUC](#auc) |
| `FairnessAbaixoRegra45` | MLOps | Info: DI entre 0,65 e 0,80 é o estado conhecido; manter uso restrito | [Fairness](#fairness) |
| `FairnessDegradada` | MLOps | Suspender uso ampliado e revisar threshold | [Fairness](#fairness) |
| `DadosDesatualizados` | DataOps | Verificar pipeline de ingestão e reprocessar | [Frescor](#frescor) |
| `VolumeAnomalo` | DataOps | Validar fonte e contrato de dados | [Volume](#volume) |
| `NulosAcimaDoLimite` | DataOps | Bloquear scoring e investigar schema | [Nulos](#nulos) |

## 4. Procedimentos

<a id="latencia"></a>
### 4.1 Latência

**Sintoma:** p95 da API acima de 200 ms por 10 minutos.

1. Confirmar no Grafana se a latência é da API ou do modelo
   (`X-Inference-Ms` vs. `X-Latency-Ms`).
2. Verificar saturação dos pods:
   ```bash
   kubectl -n creditflow top pods -l app.kubernetes.io/name=creditflow-pd-api
   kubectl -n creditflow describe hpa creditflow-pd-api
   ```
3. Se CPU/memória estiverem no limite, aumentar réplicas manualmente:
   ```bash
   kubectl -n creditflow scale deployment/creditflow-pd-api --replicas=4
   ```
4. Se a latência for do modelo e não da infraestrutura, comparar com a medição
   do notebook (`artefatos/metricas.json`). Um aumento abrupto sugere payload
   maior, cold start ou regressão de versão.
5. Se persistir por 30 minutos, avaliar rollback para a versão anterior.

**Critério de normalização:** p95 <= 200 ms por 15 minutos consecutivos.

<a id="erro"></a>
### 4.2 Taxa de erro

**Sintoma:** proporção de erros 5xx acima de 2% por 5 minutos.

1. Inspecionar logs da API:
   ```bash
   kubectl -n creditflow logs deployment/creditflow-pd-api --tail=200
   ```
2. Separar erros de aplicação (bug/contrato) de erros de dependência.
3. Se o erro começou após um deploy, executar rollback imediatamente.
4. Se for payload inválido (422), acionar o time de integração — não é falha do
   modelo.
5. Registrar o incidente com horário, versão, causa provável e ação.

<a id="indisponivel"></a>
### 4.3 Indisponibilidade

**Sintoma:** `up{job="creditflow-pd-api"} == 0` por 2 minutos.

1. Verificar pods e eventos:
   ```bash
   kubectl -n creditflow get pods -l app.kubernetes.io/name=creditflow-pd-api
   kubectl -n creditflow describe deployment/creditflow-pd-api
   ```
2. Checar readiness (`/ready`) e liveness (`/health`).
3. Se o artefato ou a identidade estiverem ausentes no container, o pod não
   sobe — validar o build e o volume de artefatos.
4. Se o último rollout falhou, reverter:
   ```bash
   kubectl -n creditflow rollout undo deployment/creditflow-pd-api
   kubectl -n creditflow rollout status deployment/creditflow-pd-api --timeout=180s
   ```
5. Confirmar recuperação com `curl https://<host>/health`.

<a id="drift"></a>
### 4.4 Drift

**Sintoma:** `model_drift_psi > 0.25` por 30 minutos.

1. Abrir `artefatos/drift_report.json` e identificar as features críticas.
2. Comparar a distribuição atual com a base de referência
   (`bases/base_monitoramento.csv`).
3. Verificar se o drift é sazonal/legítimo (ex.: mudança de política de limite)
   ou erro de ingestão.
4. Se for erro de dados, acionar DataOps e pausar o retreino.
5. Se for mudança real de população, agendar retreino e reavaliar fairness antes
   de promover.
6. **Não** promover automaticamente: retreino exige quality gate e aprovação
   humana.

<a id="auc"></a>
### 4.5 Queda de AUC

**Sintoma:** `model_roc_auc < 0.75` por 1 hora.

1. Confirmar a métrica no monitoramento de lote (não confundir com latência).
2. Comparar com o holdout documentado (`0,7827`).
3. Se a queda for confirmada e afetar decisões, executar rollback para a versão
   anterior imediatamente (SEV-2).
4. Abrir investigação de causa: drift, mudança de mix, erro de features ou
   regressão de modelo.
5. Só promover nova versão após quality gate aprovado e aprovação do Comitê de
   Risco.

<a id="fairness"></a>
### 4.6 Fairness

**Sintoma:** `model_fairness_disparate_impact < 0.65` por 1 hora.

1. Identificar o atributo e o grupo afetado em `artefatos/fairness_resumo.json`.
2. Suspender qualquer uso ampliado do modelo (manter apenas revisão humana).
3. Avaliar ajuste de threshold, reamostragem ou redefinição de features.
4. Acionar DPO e Comitê de Risco; registrar decisão e justificativa.
5. Reavaliar DI e EO antes de retomar a operação normal.

<a id="frescor"></a>
### 4.7 Frescor dos dados

**Sintoma:** `data_freshness_hours > 36` por 15 minutos.

1. Verificar o job de ingestão e o orquestrador.
2. Confirmar se a fonte publicou os dados no prazo.
3. Reprocessar a janela pendente de forma idempotente.
4. Se a fonte atrasar, comunicar o Comitê e considerar pausar o scoring em lote.
5. Registrar o atraso e o impacto no relatório de incidente.

<a id="volume"></a>
### 4.8 Volume anômalo

**Sintoma:** variação de volume acima de 20% vs. o dia anterior.

1. Comparar contagens por dia e por fonte.
2. Verificar duplicatas, reprocessamento ou falha parcial de extração.
3. Validar o contrato de dados (`scripts/validar_dados.py`).
4. Se o volume estiver incorreto, bloquear a publicação da base de features.
5. Se for crescimento legítimo, atualizar a linha de base do alerta.

<a id="nulos"></a>
### 4.9 Nulos acima do limite

**Sintoma:** `data_null_ratio > 0.02` na base de scoring.

1. Identificar as colunas afetadas e a origem (schema, join ou fonte).
2. Executar o contrato de dados:
   ```bash
   python scripts/validar_dados.py
   ```
3. Bloquear o scoring até a correção — o modelo não foi treinado para nulos
   fora do padrão.
4. Corrigir a ingestão e reprocessar.
5. Reexecutar o contrato e só liberar com `APROVADO`.

## 5. Rollback

O rollback é sempre para uma **tag imutável** já validada. Nunca se edita a
imagem em produção.

```bash
# 1. Ver o histórico de rollout
kubectl -n creditflow rollout history deployment/creditflow-pd-api

# 2. Reverter para a revisão anterior
kubectl -n creditflow rollout undo deployment/creditflow-pd-api

# 3. Acompanhar
kubectl -n creditflow rollout status deployment/creditflow-pd-api --timeout=180s

# 4. Smoke test
curl --fail https://<host>/health
curl --fail https://<host>/model-info
```

**Critério de sucesso:** pods prontos, `/health` ok, `/model-info` com a versão
esperada e latência p95 dentro do contrato.

## 6. Retreino

1. Garantir que o contrato de dados passou (`scripts/validar_dados.py`).
2. Executar o notebook de ponta a ponta.
3. Rodar o quality gate (`scripts/verificar_quality_gate.py`).
4. Revisar fairness e drift antes de qualquer promoção.
5. Registrar a aprovação no `model_identity.json` e no registry.
6. Promover primeiro para staging, executar smoke test e só então para produção
   com aprovação humana.

## 7. Gestão de mudança

- Toda mudança de modelo exige: hash do artefato, hash da base, `run_id`,
  métricas, fairness, model card, datasheet e aprovação registrada.
- O pipeline de CI/CD separa DataOps, MLOps e DevOps; a promoção para produção
  usa *environment protection* (aprovação humana).
- Mudanças de contrato de dados exigem alinhamento prévio com DataOps e MLOps.

## 8. Evidências e auditoria

| Evidência | Caminho |
|---|---|
| Identidade do modelo | `artefatos/model_identity.json` |
| Métricas e latência | `artefatos/metricas.json` |
| Fairness | `artefatos/fairness_resumo.json` |
| Drift | `artefatos/drift_report.json` |
| Quality gate | `artefatos/quality_gate.json` |
| Registry | `artefatos/registro_modelos.json` |
| Trilha da execução atual | `artefatos/trilha_auditoria.jsonl` |
| Histórico de execuções | `artefatos/historico/` |
| Contrato de dados | `artefatos/contrato_dados.json` |

A trilha é JSON Lines, com `timestamp_utc`, `etapa`, `acao`, `status`,
`entradas`, `saidas`, `detalhe` e `execucao_id`. Cada execução rotaciona a
trilha anterior para `artefatos/historico/` — nada é apagado.

## 9. Comandos úteis

```bash
# Qualidade de dados (DataOps)
python scripts/validar_dados.py

# Quality gate do modelo (MLOps)
python scripts/verificar_quality_gate.py

# Testes da API
python -m unittest discover -s tests -v

# API local
uvicorn app.main:app --app-dir infra --host 0.0.0.0 --port 8000

# Stack local com Prometheus e Grafana
docker compose -f infra/docker-compose.yml up --build

# Estado do cluster
kubectl -n creditflow get deploy,pods,hpa
kubectl -n creditflow logs deployment/creditflow-pd-api --tail=200
```

## 10. Contatos (fictícios)

| Trilha | Canal | Horário |
|---|---|---|
| DevOps / SRE | `#sre-plantao` | 24×7 |
| MLOps / Decision Science | `#decision-science` | 9h–18h |
| DataOps | `#engenharia-dados` | 9h–18h |
| Comitê de Risco | `#comite-risco` | Sob demanda |
| DPO | `#privacidade` | Sob demanda |

## 5. Retreino (MLOps)

1. Confirmar o gatilho (PSI > 0,25 por dois ciclos; AUC < 0,75; DI < 0,65 / EO > 0,20; mudança de política ou de custos) e abrir o ticket.
2. Se a causa for dado (frescor, schema, fonte), **parar** e acionar DataOps: retreinar sobre dado ruim só fixa o problema no modelo.
3. Rodar `python scripts/retreinar_modelo.py --gatilho <gatilho> --justificativa "<motivo>"`. O script usa o mesmo pipeline e hiperparâmetros do notebook, define o threshold na validação (capacidade de 25%) e avalia o teste uma única vez.
4. Ler `artefatos/quality_gate_retreino.json`:
   - `REPRODUZIDO_SEM_MUDANCA`: o modelo reconstruído é idêntico ao de produção; não há o que promover.
   - `APROVADO_PARA_STAGING`: o candidato está em `artefatos/candidatos/`; seguir o fluxo de staging, smoke test e aprovação (Comitê de Risco + DPO).
   - `REPROVADO`: ver o critério que falhou (não regressão, taxa de seleção fora de 25% ± 2 p.p., fairness em algum atributo). **Nunca** ajustar o gate para aprovar um candidato.
5. Registrar o resultado (já gravado em `registro_modelos.json`, lista `retreinos`, e em `trilha_retreino.jsonl`).

## 6. Descontinuação

Seguir os critérios da `DOCUMENTACAO.md` §2.8: marcar a versão como `archived`, mantê-la 90 dias para rollback, comunicar Comitê e DPO e atualizar o model card com a data e o motivo.
