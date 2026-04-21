from __future__ import annotations

from toy_mmrag.pipeline.models import BudgetPlan, RetrievalResult


TEXT_HINTS = {
    "date",
    "amount",
    "number",
    "invoice",
    "contract",
    "phone",
    "name",
    "table",
    "value",
}

IMAGE_HINTS = {
    "visual",
    "image",
    "chart",
    "layout",
    "signature",
    "stamp",
    "logo",
    "region",
    "position",
}


def predict_query_type(query: str, retrieval: RetrievalResult, eta: float = 1.5, tau: float = 0.8) -> str:
    tokens = set(query.lower().replace("?", "").split())
    text_score = sum(1 for t in tokens if t in TEXT_HINTS)
    image_score = sum(1 for t in tokens if t in IMAGE_HINTS)

    rd = sum(retrieval.doc_scores.values()) / max(1, len(retrieval.doc_scores))
    ri = sum(retrieval.image_scores.values()) / max(1, len(retrieval.image_scores))

    td = text_score + eta * rd
    ti = image_score + eta * ri

    if td - ti > tau:
        return "text"
    if ti - td > tau:
        return "image"
    return "multimodal"


def allocate_budget(
    predicted_type: str,
    retrieval: RetrievalResult,
    total_budget: int = 140,
    rho: float = 0.35,
    alpha_min: float = 0.2,
    alpha_max: float = 0.8,
) -> BudgetPlan:
    base_alpha = {"text": 0.7, "image": 0.3, "multimodal": 0.5}[predicted_type]
    rd = sum(retrieval.doc_scores.values()) / max(1, len(retrieval.doc_scores))
    ri = sum(retrieval.image_scores.values()) / max(1, len(retrieval.image_scores))
    alpha = max(alpha_min, min(alpha_max, base_alpha + rho * (rd - ri)))
    doc_budget = int(total_budget * alpha)
    image_budget = total_budget - doc_budget
    return BudgetPlan(
        total_budget=total_budget,
        doc_budget=doc_budget,
        image_budget=image_budget,
        predicted_type=predicted_type,
        alpha=alpha,
    )
