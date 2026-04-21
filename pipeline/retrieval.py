from __future__ import annotations

import re
from typing import Iterable, List, Tuple

from toy_mmrag.pipeline.models import DatasetExample, DocumentPage, ImageEvidence, RetrievalResult


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9\-]+", text.lower())


def overlap_score(query: str, text: str) -> float:
    q = set(tokenize(query))
    t = set(tokenize(text))
    if not q or not t:
        return 0.0
    return len(q & t) / max(1, len(q))


def _topk(items: Iterable[Tuple[object, float]], k: int) -> Tuple[list, dict[int, float]]:
    ranked = sorted(items, key=lambda x: x[1], reverse=True)[:k]
    selected = [item for item, _ in ranked]
    scores = {item.page_id: score for item, score in ranked}
    return selected, scores


def retrieve_candidates(example: DatasetExample, topk_docs: int = 5, topk_images: int = 5) -> RetrievalResult:
    doc_ranked = [(doc, overlap_score(example.query, doc.text)) for doc in example.docs]
    img_ranked = [(img, overlap_score(example.query, img.caption)) for img in example.images]

    docs, doc_scores = _topk(doc_ranked, topk_docs)
    images, image_scores = _topk(img_ranked, topk_images)
    return RetrievalResult(docs=docs, images=images, doc_scores=doc_scores, image_scores=image_scores)
