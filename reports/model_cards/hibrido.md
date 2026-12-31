# Model Card — ranqueador híbrido LightGBM v0.1.0

**Status:** DRAFT
**Bloqueios pendentes:** métricas (seção 4) e recortes por UF (seção 5) dependem da execução.

## 1. Detalhes
- Responsável: Luan Freitas
- Algoritmo: LightGBM `lambdarank` sobre candidatos de popularidade, categoria, coocorrência e embeddings
- Rastreabilidade: SHA do Git e hash dos dados registrados no MLflow e em `resultados.json`
- Licença: código MIT; artefatos treinados herdam as restrições CC BY-NC-SA 4.0 dos dados

## 2. Uso pretendido
Estudo e portfólio: ranquear produtos para o próximo pedido.

## 3. Fora do escopo
- Uso comercial (vedado pela licença dos dados).
- Produção sem teste A/B, log de impressões e retreino.

## 4. Métricas
NDCG@10 (principal), Recall@k, MAP@k, cobertura, diversidade, novidade, viés de popularidade.
Valores: TODO (`reports/resultados.md`).

## 5. Recortes
Clientes novos x com histórico (automático). Por UF: TODO.

## 6. Ética e LGPD
Sem atributos sensíveis diretos. A UF pode gerar disparidade regional (SP domina o volume).
Identificadores anonimizados pela fonte; nenhum texto ou identificador é publicado nos relatórios.

## 7. Limitações e monitoramento
Feedback só positivo, sem impressões; dados de 2016–2018. Monitorar cobertura, fatia do 1%
mais vendido e NDCG contra a popularidade recente; retreinar diariamente a popularidade.
