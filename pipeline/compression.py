from __future__ import annotations

from typing import List, Sequence

from toy_mmrag.pipeline.models import BudgetPlan, DocumentPage, ImageEvidence, RetrievalResult
from toy_mmrag.pipeline.retrieval import overlap_score, tokenize


def jaccard(a: str, b: str) -> float:
    sa = set(tokenize(a))
    sb = set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _greedy_select_docs(query: str, docs: Sequence[DocumentPage], budget: int, lam: float = 0.65) -> List[DocumentPage]:
    selected: List[DocumentPage] = []
    cost_used = 0
    remaining = list(docs)

    while remaining:
        best = None
        best_value = float("-inf")
        for doc in remaining:
            if cost_used + doc.cost > budget:
                continue
            rel = overlap_score(query, doc.text)
            red = max((jaccard(doc.text, s.text) for s in selected), default=0.0)
            score = rel - lam * red
            value = score / max(1, doc.cost)
            if value > best_value:
                best = doc
                best_value = value
        if best is None:
            break
        selected.append(best)
        cost_used += best.cost
        remaining.remove(best)
    return selected


def _greedy_select_images(
    query: str,
    images: Sequence[ImageEvidence],
    budget: int,
    lam: float = 0.65,
) -> List[ImageEvidence]:
    selected: List[ImageEvidence] = []
    cost_used = 0
    remaining = list(images)

    while remaining:
        best = None
        best_value = float("-inf")
        for image in remaining:
            if cost_used + image.cost > budget:
                continue
            rel = overlap_score(query, image.caption)
            red = max((jaccard(image.caption, s.caption) for s in selected), default=0.0)
            score = rel - lam * red
            value = score / max(1, image.cost)
            if value > best_value:
                best = image
                best_value = value
        if best is None:
            break
        selected.append(best)
        cost_used += best.cost
        remaining.remove(best)
    return selected


def compress_docs(query: str, retrieval: RetrievalResult, plan: BudgetPlan) -> List[DocumentPage]:
    return _greedy_select_docs(query, retrieval.docs, plan.doc_budget)


def compress_images(query: str, retrieval: RetrievalResult, plan: BudgetPlan) -> List[ImageEvidence]:
    return _greedy_select_images(query, retrieval.images, plan.image_budget)


def cross_modal_dedup(
    query: str,
    docs: Sequence[DocumentPage],
    images: Sequence[ImageEvidence],
    predicted_type: str,
) -> tuple[List[DocumentPage], List[ImageEvidence]]:
    kept_docs = list(docs)
    kept_images = list(images)

    for doc in list(kept_docs):
        for image in list(kept_images):
            if doc.page_id != image.page_id:
                continue
            overlap = jaccard(doc.text, image.caption)
            if overlap < 0.12:
                continue

            if predicted_type == "text":
                kept_images.remove(image)
            elif predicted_type == "image":
                kept_docs.remove(doc)
            else:
                # multimodal 下尽量同时保留，但如果图像信息非常弱则删图
                visual_keywords = ["chart", "signature", "stamp", "logo", "layout"]
                if not any(k in image.caption.lower() for k in visual_keywords):
                    kept_images.remove(image)
            break

    return kept_docs, kept_images
