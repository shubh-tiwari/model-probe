"""Find where a VLM or LLM loses accuracy, which LoRA modules to adapt, and the smallest token budget that holds accuracy."""

from .checks.schema_lint import Issue, lint, ordering_traps
from .core.dataset import Dataset, Item, load_dataset
from .core.scoring import normalize, parse_json, score
from .core.vision import Budget, smart_resize, visual_tokens

__all__ = ["Budget", "Dataset", "Issue", "Item", "lint", "load_dataset", "normalize", "ordering_traps",
           "parse_json", "score", "smart_resize", "visual_tokens"]
