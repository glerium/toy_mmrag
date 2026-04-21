from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List


@dataclass
class Evidence:
    example_id: int
    page_id: int
    cost: int
    source_modality: str


@dataclass
class DocumentPage(Evidence):
    text: str
    page_key: str = ""
    doc_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageEvidence(Evidence):
    caption: str
    page_key: str = ""
    doc_id: str = ""
    image_path: str = ""
    visual_tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RawPageImage:
    page_id: int
    page_key: str
    image_path: str
    image_bytes: bytes


@dataclass
class PageFeatures:
    example_id: int
    page_id: int
    page_key: str
    doc_id: str
    image_path: str
    ocr_text: str
    visual_summary: str
    visual_tags: list[str]
    text_density: str
    visual_density: str
    cache_path: str = ""


@dataclass
class DatasetExample:
    example_id: int
    query: str
    query_type: str
    docs: List[DocumentPage]
    images: List[ImageEvidence]
    gold_doc_pages: List[int]
    gold_image_pages: List[int]
    doc_id: str = ""
    data_split: str = ""
    page_ids: list[str] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    answer_page_idx: list[int] = field(default_factory=list)
    raw_pages: list[RawPageImage] = field(default_factory=list)
    page_features: list[PageFeatures] = field(default_factory=list)


@dataclass
class RetrievalResult:
    docs: List[DocumentPage]
    images: List[ImageEvidence]
    doc_scores: dict[int, float] = field(default_factory=dict)
    image_scores: dict[int, float] = field(default_factory=dict)


@dataclass
class BudgetPlan:
    total_budget: int
    doc_budget: int
    image_budget: int
    predicted_type: str
    alpha: float


@dataclass
class CompressionOutput:
    docs: List[DocumentPage]
    images: List[ImageEvidence]
    prompt: str
    total_cost: int
    predicted_type: str


@dataclass
class AppConfig:
    api_key: str
    base_url: str
    chat_model: str = "qwen3.5-flash"
    embedding_model: str = "qwen3-vl-embedding"
    parquet_path: str = "test-00000-of-00023.parquet"
    sample_size: int = 30
    seed: int = 7
    cache_dir: str = "toy_mmrag/cache"
    output_dir: str = "toy_mmrag/results"
    total_budget: int = 160
    topk_docs: int = 8
    topk_images: int = 8

    def cache_root(self) -> Path:
        return Path(self.cache_dir)

    def results_root(self) -> Path:
        return Path(self.output_dir)
