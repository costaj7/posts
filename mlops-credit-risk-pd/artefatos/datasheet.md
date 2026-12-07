# Datasheet — uci-credit-default v1.0.0

## 1. Motivação
Base pública usada para estudar risco de inadimplência de cartão de crédito e demonstrar um pipeline de MLOps auditável. O contexto de negócio (CrediFlow Pay) é fictício.

## 2. Composição
- **Origem:** UCI Machine Learning Repository - Default of Credit Card Clients (ID 350).
- **Fonte:** https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip.
- **Registros:** 29,965 após deduplicação (30.000 originais).
- **Colunas:** 24; alvo `inadimplente` (1 = inadimplência no mês seguinte).
- **Taxa de inadimplência:** 22.13%.
- **Atributos sensíveis:** sexo, escolaridade, estado civil e idade — excluídos das features e usados apenas em auditoria.

## 3. Coleta e período
Dados históricos de clientes de cartão de crédito em Taiwan, referentes a 2005. Não houve coleta primária; a base foi obtida do repositório UCI.

## 4. Pré-processamento
- remoção de ID
- deduplicação exata
- padronização de categorias
- split estratificado 60/20/20
- Categorias 0/5/6 de escolaridade e 0 de estado civil foram agrupadas em "Outros".
- ID removido por minimização de dados.

## 5. Usos recomendados
- Estudo de risco de crédito, comparação de modelos e demonstração de MLOps.
- Auditoria de fairness e de estabilidade.

## 6. Usos não recomendados
- Decisão real de crédito sem revalidação e adequação regulatória.
- Inferência sobre a população brasileira ou sobre períodos recentes.
- Qualquer uso que viole a licença/origem da base.

## 7. Distribuição e manutenção
- **Versão:** 1.0.0.
- **Hash SHA-256:** `6660668a3bef6693800e4aff2f644ceda679347f7b8330b53fc35384cb3f7ed2`.
- **Manutenção:** nova versão exige novo hash, nova validação de contrato e reavaliação do modelo.
- **Retenção:** dados brutos versionados; features derivadas recalculáveis a partir da base.

## 8. Considerações éticas
A base contém atributos demográficos e financeiros. Mesmo sendo pública, o uso deve respeitar minimização, finalidade e transparência. A exclusão de atributos protegidos do modelo não elimina viés residual; por isso a auditoria de fairness é obrigatória.
