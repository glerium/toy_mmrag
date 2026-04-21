from __future__ import annotations

from statistics import mean
from typing import Iterable

from toy_mmrag.pipeline.classifier import allocate_budget, predict_query_type
from toy_mmrag.pipeline.compression import compress_docs, compress_images, cross_modal_dedup
from toy_mmrag.pipeline.models import CompressionOutput, DatasetExample, DocumentPage, ImageEvidence
from toy_mmrag.pipeline.retrieval import retrieve_candidates


def build_prompt(query: str, docs: Iterable[DocumentPage], images: Iterable[ImageEvidence]) -> str:
    lines = [
        "Task: Answer the question using compressed multimodal evidence.",
        f"Question: {query}",
        "Docs:",
    ]
    docs = list(docs)
    images = list(images)
    for doc in docs:
        lines.append(f"- Page {doc.page_id} OCR: {doc.text}")
    lines.append("Images:")
    for image in images:
        lines.append(f"- Page {image.page_id} Image: {image.caption}")
    lines.append("Answer requirement: be concise and evidence-grounded.")
    return "\n".join(lines)


def total_cost(docs: Iterable[DocumentPage], images: Iterable[ImageEvidence]) -> int:
    return sum(d.cost for d in docs) + sum(i.cost for i in images)


def run_full_method(example: DatasetExample, total_budget: int = 140) -> CompressionOutput:
    retrieval = retrieve_candidates(example, topk_docs=5, topk_images=5)
    predicted_type = predict_query_type(example.query, retrieval)
    plan = allocate_budget(predicted_type, retrieval, total_budget=total_budget)
    docs = compress_docs(example.query, retrieval, plan)
    images = compress_images(example.query, retrieval, plan)
    docs, images = cross_modal_dedup(example.query, docs, images, predicted_type)
    prompt = build_prompt(example.query, docs, images)
    return CompressionOutput(
        docs=docs,
        images=images,
        prompt=prompt,
        total_cost=total_cost(docs, images),
        predicted_type=predicted_type,
    )


def run_docs_only(example: DatasetExample, total_budget: int = 140) -> CompressionOutput:
    retrieval = retrieve_candidates(example, topk_docs=5, topk_images=5)
    predicted_type = predict_query_type(example.query, retrieval)
    plan = allocate_budget("text", retrieval, total_budget=total_budget)
    docs = compress_docs(example.query, retrieval, plan)
    images = retrieval.images
    prompt = build_prompt(example.query, docs, images)
    return CompressionOutput(
        docs=docs,
        images=images,
        prompt=prompt,
        total_cost=total_cost(docs, images),
        predicted_type=predicted_type,
    )


def run_no_compression(example: DatasetExample, topk_docs: int = 5, topk_images: int = 5) -> CompressionOutput:
    retrieval = retrieve_candidates(example, topk_docs=topk_docs, topk_images=topk_images)
    prompt = build_prompt(example.query, retrieval.docs, retrieval.images)
    return CompressionOutput(
        docs=retrieval.docs,
        images=retrieval.images,
        prompt=prompt,
        total_cost=total_cost(retrieval.docs, retrieval.images),
        predicted_type="n/a",
    )


def toy_is_correct(example: DatasetExample, output: CompressionOutput) -> bool:
    doc_pages = {d.page_id for d in output.docs}
    image_pages = {i.page_id for i in output.images}
    doc_hit = all(page in doc_pages for page in example.gold_doc_pages)
    image_hit = all(page in image_pages for page in example.gold_image_pages)
    return doc_hit and image_hit


def summarize_outputs(name: str, examples: list[DatasetExample], outputs: list[CompressionOutput]) -> dict:
    scores = [toy_is_correct(ex, out) for ex, out in zip(examples, outputs)]
    return {
        "method": name,
        "toy_accuracy": mean(1.0 if x else 0.0 for x in scores),
        "avg_cost": mean(out.total_cost for out in outputs),
        "avg_docs": mean(len(out.docs) for out in outputs),
        "avg_images": mean(len(out.images) for out in outputs),
    }
