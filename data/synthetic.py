from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List

from toy_mmrag.pipeline.models import DatasetExample, DocumentPage, ImageEvidence


TEXT_FIELDS = [
    ("invoice number", "INV-2024-318"),
    ("date", "2024-03-15"),
    ("amount", "$4,280"),
    ("customer name", "Acme Trading"),
    ("phone", "021-556677"),
    ("contract id", "CT-91"),
]

VISUAL_FIELDS = [
    ("signature", "signed at bottom right"),
    ("stamp", "red circular stamp"),
    ("layout", "two-column layout"),
    ("chart", "line chart showing upward trend"),
    ("logo", "blue company logo"),
    ("table", "dense financial table"),
]


def _page_cost(text: str) -> int:
    return max(8, len(text.split()))


def _image_cost(caption: str) -> int:
    return 24 + len(caption.split())


def build_synthetic_dataset(num_examples: int = 36, seed: int = 7) -> List[DatasetExample]:
    random.seed(seed)
    examples: List[DatasetExample] = []
    query_types = ["text", "image", "multimodal"]

    for ex_idx in range(num_examples):
        qtype = query_types[ex_idx % len(query_types)]
        pages: List[DocumentPage] = []
        images: List[ImageEvidence] = []

        num_pages = random.randint(4, 7)
        support_page = random.randint(1, num_pages)

        selected_text = random.choice(TEXT_FIELDS)
        selected_visual = random.choice(VISUAL_FIELDS)

        for page_id in range(1, num_pages + 1):
            text_fields = random.sample(TEXT_FIELDS, k=3)
            visual_fields = random.sample(VISUAL_FIELDS, k=2)

            if page_id == support_page:
                if selected_text not in text_fields:
                    text_fields[0] = selected_text
                if selected_visual not in visual_fields:
                    visual_fields[0] = selected_visual

            text = (
                f"page {page_id} contains "
                + ", ".join(f"{k} {v}" for k, v in text_fields)
                + "."
            )
            caption = (
                f"page {page_id} image shows "
                + ", ".join(v for _, v in visual_fields)
                + "."
            )

            pages.append(
                DocumentPage(
                    example_id=ex_idx,
                    page_id=page_id,
                    text=text,
                    cost=_page_cost(text),
                    source_modality="doc",
                )
            )
            images.append(
                ImageEvidence(
                    example_id=ex_idx,
                    page_id=page_id,
                    caption=caption,
                    cost=_image_cost(caption),
                    source_modality="image",
                )
            )

        if qtype == "text":
            query = f"What is the {selected_text[0]}?"
            gold_doc_pages = [support_page]
            gold_image_pages = []
        elif qtype == "image":
            query = f"Which visual clue appears on the page, especially the {selected_visual[0]}?"
            gold_doc_pages = []
            gold_image_pages = [support_page]
        else:
            query = (
                f"Using the {selected_text[0]} and the visual {selected_visual[0]}, "
                "which page best supports the answer?"
            )
            gold_doc_pages = [support_page]
            gold_image_pages = [support_page]

        examples.append(
            DatasetExample(
                example_id=ex_idx,
                query=query,
                query_type=qtype,
                docs=pages,
                images=images,
                gold_doc_pages=gold_doc_pages,
                gold_image_pages=gold_image_pages,
            )
        )

    return examples
