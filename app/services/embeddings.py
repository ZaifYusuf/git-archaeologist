import re
import numpy as np
from sentence_transformers import SentenceTransformer
from ..config import settings

STOP_PATTERNS = [
    r"^merge branch.*", r"^merge pull request.*", r"^wip\b", r"^bump version.*",
    r"^update readme.*", r"^chore\(.*\):", r"^revert .*",
]
_stop_re = re.compile("|".join(STOP_PATTERNS), re.IGNORECASE)

_embedder = SentenceTransformer(settings.EMBED_MODEL_NAME)

def clean_message(msg: str) -> str:
    msg = msg.strip().split("\n", 1)[0]
    msg = re.sub(r"#\d+", "", msg)
    msg = re.sub(r"\s+", " ", msg).lower()
    if _stop_re.match(msg):
        return ""
    return msg

def embed_texts(texts: list[str]) -> np.ndarray:
    return _embedder.encode(texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
