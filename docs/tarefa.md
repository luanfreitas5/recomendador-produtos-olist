# Tarefa e split temporal

## Tarefa
Para cada cliente com pedido na janela de avaliação, ranquear o catálogo e prever os produtos
do **primeiro** pedido após o corte. A mesma lista é avaliada no nível de **categoria**
(escores de itens agregados), porque o nível de produto é extremamente esparso.

## Split
Cortes globais por `order_purchase_timestamp` (`configs/config.yaml`):

| Janela | Período | Uso |
|---|---|---|
| Treino | antes de 2018-03-01 | ajuste |
| Validação | 2018-03-01 a 2018-05-31 | escolha de parâmetros |
| Teste | 2018-06-01 a 2018-08-31 | avaliação final (treino = tudo antes de 2018-06-01) |

Não se usa leave-one-out por usuário: com recompra rara quase ninguém teria histórico, e o
histórico de um cliente poderia conter eventos posteriores ao alvo de outro.

## Controles de vazamento
- Ponto único de corte em `features/history.py`.
- Avaliações entram pela data de resposta, não pela data do pedido.
- O ranqueador aprende com atributos anteriores a `corte - 90 dias` e rótulos dentro dessa janela.
- O encoder de texto é pré-treinado e não é ajustado nos dados.

## Ressalvas
- O status do pedido (cancelado/indisponível) é o final, conhecido depois da compra.
- A UF usada para cliente novo é a do próprio pedido, assumida como conhecida na sessão.
- A popularidade fica congelada no corte durante os três meses de teste; em produção ela seria
  recalculada diariamente, o que tende a favorecer a popularidade recente.
