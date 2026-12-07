# Model Card — CrediFlow PD 30 dias (creditflow-pd v1.0.0)

**Status:** producao_restrita | **Risco:** Alto | **Supervisão humana:** sim  
**Gerado em:** 2026-12-03T00:37:29.428182+00:00 | **Run:** run-20261202213722-6d73a4

## 1. Detalhes
- **Tarefa:** classificacao_binaria — inadimplente (1 = inadimplência em 30 dias).
- **Framework:** scikit-learn 1.7.2; artefato em pipeline completo em joblib.
- **Base:** uci-credit-default v1.0.0 (29,965 registros; 22.13% de inadimplência).
- **Hash do artefato:** `18591b4cf4088c7a759484d66187a9e77f792780bced9cecc2e95ce732decaf5`.
- **Algoritmo:** HistGradientBoostingClassifier (scikit-learn); versão do modelo `1.0.0`; baseline arquivado `0.1.0` (regressão logística).
- **Objetivo de negócio:** Ordenar o risco de inadimplência em 30 dias para priorizar 25% da carteira em revisão humana de limite, reduzindo perdas sem negativa automática.
- **Pipeline:** FunctionTransformer(app.features.criar_features): features derivadas e remoção de atributos protegidos → ColumnTransformer + SimpleImputer(mediana): 25 features numéricas → HistGradientBoostingClassifier: classificador final (sem calibrador explícito).
- **Treino:** treino + validação (23.972 linhas); teste (5.993) intocado até a avaliação final.

### 1.1 Hiperparâmetros
| Hiperparâmetro | Valor |
|---|---|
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

### 1.2 Calibração
ECE no holdout: **0.0120** (limite 0.02; status `BEM_CALIBRADO`); inclinação de calibração 0.916. O pipeline não usa calibrador explícito: a afirmação de calibração vale para o holdout medido e deve ser revalidada a cada retreino.

## 2. Uso previsto
- Priorizar clientes para revisão humana de limite.
- Apoiar a decisão de crédito com probabilidade de inadimplência (calibração verificada por ECE no holdout).
- Monitorar risco de carteira em ciclos mensais.

## 3. Fora de escopo / uso proibido
- Negativa automática de crédito sem revisão humana.
- Definição de preço, taxa ou limite final sem validação do comitê.
- Uso fora do público e do produto para os quais foi validado.
- Decisões sobre pessoas sem direito a contestação e explicação.

## 4. Como o modelo decide
O modelo produz uma probabilidade de inadimplência. A decisão operacional é binária: clientes acima do threshold `0.2753` entram na fila de revisão humana; os demais seguem o fluxo normal. O threshold foi definido pela capacidade de revisão de 25% da carteira, não por 0,5.

## 5. Métricas no holdout
| Métrica | Valor |
|---|---|
| ROC AUC | 0.7827 |
| PR AUC | 0.5536 |
| KS | 0.4322 |
| Brier | 0.1350 |
| Precisão | 0.4990 |
| Recall | 0.5709 |
| F1 | 0.5325 |
| Taxa de seleção | 25.31% |
| Latência p95 | 6.28 ms |

## 6. Fairness
- **Sexo:** DI 0.810; EO 0.002; status OK.
- **Faixa de idade:** DI 0.796; EO 0.155; status ATENCAO.
- **Escolaridade:** DI 0.723; EO 0.060; status ATENCAO.
- **Estado civil:** DI 0.992; EO 0.015; status OK.
- **Resultado agregado:** ATENCAO (piso de DI 0.723; teto de EO 0.155).

Atributos protegidos **não são features** do modelo; são usados apenas nesta auditoria. Ainda assim, há disparidade residual por escolaridade, o que exige uso restrito e mitigação antes de qualquer decisão automatizada. Mitigação testada: *reweighing* por escolaridade (ganho de DI +0.011; perda de AUC +0.0017; adotada: não). O DI de escolaridade no holdout tem IC95% de [0.638; 0.817].

## 7. Limitações
- Base histórica de 2005, de Taiwan; não representa necessariamente a população atual da CrediFlow Pay.
- Split aleatório por falta de data individual; em produção, exige validação temporal.
- A matriz de custos (FN R$ 1.000; FP R$ 150) é uma premissa, não um valor contábil.
- O modelo não incorpora variáveis macroeconômicas nem eventos de vida do cliente.
- Fairness medida em quatro atributos (sexo, idade, escolaridade, estado civil); renda e região não estavam disponíveis.
- Sem explicabilidade local por cliente (SHAP/LIME) nesta versão; exigida antes de qualquer ampliação de uso.

## 8. Considerações éticas e recomendações
- Manter **humano no loop** e registrar justificativa da decisão final.
- Garantir **explicação** e canal de contestação (LGPD, art. 20).
- Monitorar **DI/EO** mensalmente e investigar escolaridade antes de ampliar o uso.
- Revalidar a calibração e o threshold a cada mudança de política de crédito.
- Não usar o score como única evidência de negativa de crédito.

## 9. Retreino e descontinuação
**Gatilhos de retreino:**
- PSI > 0,25 em feature relevante por 2 ciclos
- AUC < 0,75 em janela móvel de 30 dias (alerta em < 0,76)
- DI < 0,65 ou EO > 0,20 (alerta em DI < 0,80 ou EO > 0,10)
- Mudança de política de crédito ou da matriz de custos

**Regras do gate de retreino:**
- AUC >= 0,75, PR AUC >= 0,50, Brier <= 0,18
- Sem regressão material vs. produção: queda de AUC <= 0,005 e alta de Brier <= 0,002
- Taxa de seleção em 25% +/- 2 p.p. (capacidade operacional)
- Fairness: TODOS os atributos com DI >= 0,65 e EO <= 0,20
- Promoção: nunca automática; staging, smoke test e aprovação do Comitê de Risco + DPO.

**Critérios de descontinuação:**
- AUC < 0,75 confirmada em duas janelas mensais consecutivas, sem recuperação após retreino
- DI < 0,65 ou EO > 0,20 persistente após mitigação
- Mudança regulatória ou de produto que invalide o escopo validado
- Substituição por versão MAJOR aprovada (a anterior vai para 'archived' e é mantida 90 dias para rollback)
- Incidente SEV-1 de decisão em massa errada sem causa-raiz comprovada
- Ausência de revalidação por mais de 12 meses

**Revalidação obrigatória:** a cada 12 meses, mesmo sem alerta.
