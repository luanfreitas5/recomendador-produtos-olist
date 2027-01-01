# 🛒 Recomendador híbrido de produtos para o e-commerce brasileiro (Olist)

![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/c%C3%B3digo-MIT-green)
![Dados](https://img.shields.io/badge/dados-CC%20BY--NC--SA%204.0-lightgrey)

Recomendar o **próximo produto e a próxima categoria** em um marketplace onde quase ninguém
compra duas vezes, avaliando de forma que não engane: corte temporal global, ranking completo,
baselines obrigatórios e intervalos de confiança.

> **Status:** resultados ainda não gerados. Os números saem de `make all`, em
> `reports/resultados.md` e `reports/metrics/resultados.json`.

## 🎯 Problema

- **Decisão apoiada:** quais produtos mostrar a um cliente em sua próxima visita.
- **Unidade e momento:** um cliente (`customer_unique_id`); previsão do primeiro pedido dele
  após o corte, usando apenas o que existia antes.
- **Métrica principal:** NDCG@10 de produto (a posição na vitrine importa). Secundárias:
  Recall@k, MAP@k, cobertura, diversidade, novidade e viés de popularidade.

## 🗂️ Dados, licença e termos de uso

| Item | Valor |
|---|---|
| Fonte | [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) |
| Licença | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.pt-br) |
| Permite | usar e adaptar com atribuição à Olist |
| Proíbe | **uso comercial**; derivados dos dados devem manter a mesma licença |
| Privacidade | identificadores já anonimizados; textos de avaliação não são registrados em log |
| Detalhes | [Datasheet](reports/datasheets/olist.md) |

Confirme a licença na página do Kaggle antes de reutilizar. A licença MIT deste repositório
cobre **somente o código**; os dados não são redistribuídos.

## ⚠️ Feedback implícito e suas limitações

O sinal é a **compra** (implícito, só positivo); a nota da avaliação entra apenas como atributo.

- Não há negativos: item não comprado não significa item rejeitado.
- Não há log de impressões nem cliques: não é possível corrigir viés de exposição; um modelo
  que imita a popularidade histórica é favorecido pela avaliação offline.
- Só se avalia quem comprou; visitantes que desistiram são invisíveis.
- Avaliações chegam depois da compra e apenas são usadas se respondidas antes do corte.

## 🧪 Protocolo

```
treino            | validação (escolha de parâmetros) | teste (uma vez)
< 2018-03-01      | 2018-03-01 a 2018-05-31           | 2018-06-01 a 2018-08-31
```

- Catálogo, popularidade, coocorrência, embeddings por item e ranqueador só usam o passado.
- Produtos sem venda anterior ao corte **contam como erro**, e a proporção é reportada.
- Recompra do mesmo produto é permitida (`evaluation.exclude_seen`).
- IC 95% por bootstrap sobre clientes e diferença pareada contra a popularidade recente.

## 🤖 Modelos

| Modelo | Ideia |
|---|---|
| `random` | baseline obrigatório |
| `popularity` / `popularity_recent` | mais vendidos no total / nos últimos N dias |
| `top_category` | populares da categoria que o cliente mais comprou |
| `item_knn` | coocorrência item-item |
| `embedding` | avaliações em português (sentence-transformers) + FAISS |
| `hybrid` | LightGBM lambdarank sobre candidatos e atributos dos anteriores |

Não há fatoração de matrizes (ALS): com esparsidade tão alta e recompra rara o ganho esperado
não justifica a dependência. É uma hipótese, listada em [docs/relatorio.md](docs/relatorio.md).

## ❄️ Cold-start

| Caso | Estratégia |
|---|---|
| Cliente novo | popularidade recente e popularidade na UF (assume UF conhecida pela sessão) |
| Produto sem avaliação | centróide de embeddings da categoria |
| Produto novo | entra no catálogo via `new_items` com o centróide; recomenda-se reservar um espaço de exploração na vitrine |

O Olist não informa a data de cadastro, então o efeito de produto novo é medido por
**simulação**: ocultam-se vendas e avaliações de 20% dos produtos.

## 🔁 Reproduzir

Requisitos: [uv](https://docs.astral.sh/uv/), `make` (ou os comandos `uv run` do Makefile) e
um token do Kaggle.

```bash
cp .env.example .env              # preencha as credenciais do Kaggle
uv lock                           # apenas na primeira vez; versione o uv.lock
uv sync --all-groups
uv run detect-secrets scan > .secrets.baseline
make all                          # download, preparo, diagnóstico e experimento
make check                        # lint, tipos, segurança, qualidade e testes
```

Sem `make`: `uv run python src/main.py all`. No PowerShell, grave a baseline com
`uv run detect-secrets scan | Set-Content -Encoding utf8 .secrets.baseline`.

A primeira execução baixa o modelo de embeddings do Hugging Face. MLflow:
`uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

No macOS, instale o OpenMP (`brew install libomp`) e exporte `OMP_NUM_THREADS=1`: o `torch` e o
LightGBM carregam runtimes OpenMP distintos e, sem esse limite, o processo pode falhar com
*segmentation fault*.

## 🧱 Estrutura

```
configs/     YAML validados por Pydantic
src/         data, features, models, metrics, evaluation, analysis, pipelines, main.py
tests/       dados sintéticos (sem dados reais nem download de modelo)
data/        bronze -> silver -> gold (fora do Git)
docs/        diagnóstico e relatório
reports/     resultados, figuras, model card e datasheet
```

## 📄 Licença

Código: MIT ([LICENSE](LICENSE)). Dados: CC BY-NC-SA 4.0, © Olist.
