# Datasheet — Brazilian E-Commerce Public Dataset by Olist

## 1. Motivação
Publicado pela Olist no Kaggle para estudo de e-commerce brasileiro.

## 2. Composição
Pedidos reais e anonimizados de 2016 a 2018. Usados: clientes, pedidos, itens, produtos e
avaliações. Contratos em `src/schemas/dataset.py`. Volumes: ver `docs/diagnostico.md`.

## 3. Coleta
Fornecido pela empresa; obtido aqui pela API do Kaggle, com snapshot e manifesto SHA-256.

## 4. Pré-processamento
- Excluídos pedidos `canceled` e `unavailable`.
- Cliente = `customer_unique_id`.
- Categoria ausente vira `sem_categoria`.
- Avaliações apenas de pedidos com um único produto (evita atribuição ambígua).

## 5. Usos
Pesquisa e portfólio. Desaconselhado: uso comercial e qualquer tentativa de reidentificação.
Vieses: concentração geográfica no Sudeste; só transações concluídas.

## 6. Distribuição
CC BY-NC-SA 4.0. Não redistribuído neste repositório.

## 7. Manutenção
Dataset estático; novos downloads geram novos snapshots.

## 8. LGPD
Dados anonimizados na fonte. Textos livres podem conter informação pessoal residual: não são
registrados em log, publicados ou versionados.
