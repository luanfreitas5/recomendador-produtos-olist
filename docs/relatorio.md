# Relatório: o que funcionou, o que não funcionou e por quê

> **Rascunho.** O experimento ainda não foi executado. As hipóteses abaixo foram registradas
> **antes** dos resultados, para serem confirmadas ou rejeitadas com `reports/resultados.md`.

## Hipóteses

| # | Hipótese | Onde verificar | Resultado |
|---|---|---|---|
| H1 | Popularidade recente é difícil de superar no conjunto geral, pois quase todos os clientes são novos | comparação pareada | TODO |
| H2 | Categoria e item-kNN só ajudam clientes com histórico | tabela "com histórico" | TODO |
| H3 | Embeddings de avaliações captam afinidade, mas comprar de novo um similar é raro | `embedding` x `top_category` | TODO |
| H4 | O híbrido supera os componentes, com ganho concentrado em poucos atributos | importância dos atributos | TODO |
| H5 | No nível de categoria as métricas são bem maiores que no de produto | tabelas de categoria | TODO |
| H6 | Para produto novo, o centróide da categoria supera a popularidade (que é nula) | simulação | TODO |

## O que funcionou
TODO: só afirmar ganho quando o IC pareado excluir zero.

## O que não funcionou e por quê
TODO: relacionar cada falha ao diagnóstico (recompra, esparsidade, itens novos).

## Análise de erros
TODO: clientes com histórico em que o híbrido erra e a popularidade acerta.

## Limitações e próximos passos
- Um único corte de teste; avaliar vários cortes (backtesting).
- Sem impressões nem cliques; impacto real exige teste A/B.
- ALS/BPR não implementados (hipótese de baixo ganho não testada).
- Sazonalidade (ex.: Black Friday) não modelada.
