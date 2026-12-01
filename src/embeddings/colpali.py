"""ColPali-family multivector embeddings (late interaction) for page images and queries."""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from src.utils.timing import timed

log = logging.getLogger(__name__)


def _model_classes(model_name: str):
    """Pick the colpali-engine model/processor classes from the checkpoint name."""
    from colpali_engine import models as m

    name = model_name.lower()
    if "colqwen2.5" in name or "colqwen2_5" in name:
        return m.ColQwen2_5, m.ColQwen2_5_Processor
    if "colqwen2" in name:
        return m.ColQwen2, m.ColQwen2Processor
    if "colsmol" in name or "idefics3" in name:
        return m.ColIdefics3, m.ColIdefics3Processor
    if "colpali" in name:
        return m.ColPali, m.ColPaliProcessor
    raise ValueError(f"Don't know which colpali-engine class loads {model_name!r}")


class ColPaliEmbedder:
    def __init__(self, model_name: str, device: str | None = None, longest_edge: int = 0):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        model_cls, proc_cls = _model_classes(model_name)
        with timed(f"load {model_name} on {self.device}"):
            self.model = model_cls.from_pretrained(model_name, dtype=dtype, device_map=self.device).eval()
            self.processor = proc_cls.from_pretrained(model_name)
        if longest_edge:
            self._set_longest_edge(longest_edge)

    def _set_longest_edge(self, edge: int) -> None:
        """Idefics3 (ColSmol) upsamples pages to 2048px = 17 tiles of 512px. 1024px -> ~5 tiles,
        ~3x faster on CPU with little retrieval loss. Only applies to processors with `longest_edge`."""
        ip = getattr(self.processor, "image_processor", None)
        size = getattr(ip, "size", None)
        if size is not None and getattr(size, "longest_edge", None) is not None:
            ip.size = {"longest_edge": edge}
            log.info("Embedding pages at longest_edge=%d", edge)
        else:
            log.info("EMBED_LONGEST_EDGE ignored for %s", self.model_name)

    @torch.inference_mode()
    def embed_images(self, images: list[Image.Image], batch_size: int = 4) -> list[np.ndarray]:
        """Each page -> (n_patches, dim) float32 array."""
        out: list[np.ndarray] = []
        with timed(f"embed {len(images)} image(s)"):
            for i in range(0, len(images), batch_size):
                batch = self.processor.process_images(images[i : i + batch_size]).to(self.model.device)
                embs = self.model(**batch)
                out.extend(self._unpad(embs, batch["attention_mask"]))
        return out

    @torch.inference_mode()
    def embed_query(self, query: str) -> np.ndarray:
        with timed("embed query"):
            batch = self.processor.process_queries([query]).to(self.model.device)
            embs = self.model(**batch)
            return self._unpad(embs, batch["attention_mask"])[0]

    @staticmethod
    def _unpad(embs: torch.Tensor, mask: torch.Tensor) -> list[np.ndarray]:
        # Drop padding tokens so they don't take part in MaxSim scoring.
        return [e[m.bool()].float().cpu().numpy() for e, m in zip(embs, mask)]

    @property
    def dim(self) -> int:
        return int(self.embed_query("dimension probe").shape[-1])


@lru_cache(maxsize=2)
def get_embedder(model_name: str, longest_edge: int = 0) -> ColPaliEmbedder:
    return ColPaliEmbedder(model_name, longest_edge=longest_edge)
