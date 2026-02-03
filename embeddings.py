from sentence_transformers import SentenceTransformer
from typing import List, Union

# Load model once
_MODEL = SentenceTransformer("all-MiniLM-L6-v2")


def embed(texts: Union[str, List[str]]) -> List[List[float]]:
    """Return list of embeddings for input texts.

    Args:
        texts: single string or list of strings

    Returns:
        List of float vectors
    """
    if isinstance(texts, str):
        texts = [texts]
    embs = _MODEL.encode(texts, show_progress_bar=False)
    # Convert to native python floats
    return [[float(x) for x in vec] for vec in embs]


def embed_one(text: str) -> List[float]:
    return embed(text)[0]
