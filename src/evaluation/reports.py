"""Geração de ``resultados.json``, ``resultados.md`` e figura."""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASELINE = "popularity_recent"


def build_verdict(name: str, delta: dict[str, float]) -> str:
    """Traduz a diferença pareada contra o baseline em uma frase.

    Parameters
    ----------
    name : str
        Modelo comparado.
    delta : dict[str, float]
        ``mean``, ``low`` e ``high`` da diferença.

    Returns
    -------
    str
        Conclusão compatível com o intervalo.

    Examples
    --------
    >>> build_verdict("m", {"mean": 0.1, "low": 0.05, "high": 0.2})
    'm: superou a popularidade recente (Δ=+0.1000, IC [+0.0500; +0.2000])'
    """
    interval = f"(Δ={delta['mean']:+.4f}, IC [{delta['low']:+.4f}; {delta['high']:+.4f}])"
    if delta["low"] > 0:
        return f"{name}: superou a popularidade recente {interval}"
    if delta["high"] < 0:
        return f"{name}: ficou abaixo da popularidade recente {interval}"
    return f"{name}: sem diferença conclusiva contra a popularidade recente {interval}"


def _format(entry: dict[str, float] | None) -> str:
    """Formata média com intervalo."""
    if entry is None:
        return "-"
    return f"{entry['mean']:.4f} [{entry['low']:.4f}; {entry['high']:.4f}]"


def build_report(results: dict[str, Any], k: int) -> str:
    """Monta o relatório em Markdown.

    Parameters
    ----------
    results : dict[str, Any]
        Conteúdo de ``resultados.json``.
    k : int
        Valor principal de k.

    Returns
    -------
    str
        Markdown com protocolo, tabelas e vereditos.

    Examples
    --------
    >>> text = build_report(results, 10)  # doctest: +SKIP
    """
    protocol = results["protocol"]
    lines = [
        "# Resultados (gerado automaticamente; não editar)",
        "",
        f"- Corte de teste: {protocol['test_cutoff']} até {protocol['test_end']}",
        f"- Casos (clientes): {protocol['n_cases']}, dos quais {protocol['warm_share']:.1%} "
        "com histórico",
        f"- Itens de teste inexistentes no treino (contam como erro): "
        f"{protocol['cold_item_share']:.1%}",
        f"- Catálogo: {protocol['n_items']} produtos, {protocol['n_categories']} categorias",
    ]
    for level, title in (("product", "Produto"), ("category", "Categoria")):
        for segment, label in (("all", "todos"), ("warm", "com histórico"), ("cold", "novos")):
            lines += [
                "",
                f"## {title} — clientes: {label}",
                "",
                f"| Modelo | Recall@{k} | NDCG@{k} | MAP@{k} |",
                "|---|---|---|---|",
            ]
            for name, model in results["models"].items():
                cells = [
                    _format(model["summary"].get(f"{segment}/{level}_{metric}_at_{k}"))
                    for metric in ("recall", "ndcg", "map")
                ]
                lines.append(f"| {name} | {' | '.join(cells)} |")

    lines += [
        "",
        "## Além da acurácia (nível de produto)",
        "",
        "| Modelo | Cobertura | Diversidade | Novidade | Percentil de popularidade | "
        "Fatia do 1% | Gini |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, model in results["models"].items():
        b = model["beyond"]
        lines.append(
            f"| {name} | {b['coverage']:.2%} | {b['diversity']:.3f} | {b['novelty']:.2f} | "
            f"{b['popularity_percentile']:.3f} | {b['head_share']:.1%} | {b['gini']:.3f} |"
        )

    lines += ["", f"## Comparação pareada (NDCG@{k} de produto)", ""]
    lines += [
        f"- {build_verdict(name, model['delta'])}"
        for name, model in results["models"].items()
        if name != BASELINE
    ]
    lines += ["", "## Produto novo (simulação)", "", "```json"]
    lines += [json.dumps(results["item_cold_start"], indent=2), "```", ""]
    lines += ["## Importância dos atributos do híbrido (divisões)", ""]
    lines += [f"- {name}: {value}" for name, value in results["feature_importance"].items()]
    lines += ["", "> Resultado offline; o impacto em produção exige um teste A/B.", ""]
    return "\n".join(lines)


def write_reports(results: dict[str, Any], reports_dir: Path, k: int) -> None:
    """Grava JSON, Markdown e a figura de NDCG.

    Parameters
    ----------
    results : dict[str, Any]
        Resultados do experimento.
    reports_dir : Path
        Diretório ``reports/``.
    k : int
        Valor principal de k.

    Examples
    --------
    >>> write_reports(results, Path("reports"), 10)  # doctest: +SKIP
    """
    (reports_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics" / "resultados.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports_dir / "resultados.md").write_text(build_report(results, k), encoding="utf-8")

    names = list(results["models"])
    entries = [results["models"][n]["summary"][f"all/product_ndcg_at_{k}"] for n in names]
    means = [e["mean"] for e in entries]
    errors = [
        [max(e["mean"] - e["low"], 0) for e in entries],
        [max(e["high"] - e["mean"], 0) for e in entries],
    ]
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.barh(names, means, xerr=errors, color="#2a6f97")
    axis.set_title(f"NDCG@{k} por modelo (IC por bootstrap)")
    axis.set_xlabel(f"NDCG@{k} de produto")
    axis.invert_yaxis()
    figure.tight_layout()
    for extension in ("png", "svg"):
        figure.savefig(reports_dir / "figures" / f"ndcg_por_modelo.{extension}", dpi=300)
    plt.close(figure)
