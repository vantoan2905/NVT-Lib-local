"""Local GPU OCR provider and NVT-Core plugin factory."""
from typing import TYPE_CHECKING

from .provider import MinerUProvider

if TYPE_CHECKING:
    from nvt_ocr_core import OCRConfig


def create_provider(config: "OCRConfig") -> MinerUProvider:
    return MinerUProvider(device=config.device)


__all__ = ["MinerUProvider", "create_provider"]
