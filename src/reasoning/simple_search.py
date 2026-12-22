"""Étape 4 : première recherche par le sens (sans base de données).

Idée :
  1. On transforme la question en embedding (768 nombres).
  2. On compare cet embedding à celui de chaque morceau.
  3. On garde les morceaux les plus proches : ce sont les plus pertinents.

La comparaison utilise la "similarité cosinus" :
  1.0 = même sens, 0.0 = aucun rapport.

Plus tard, Qdrant fera exactement ce travail, mais beaucoup plus vite
quand il y aura des milliers de documents.

Utilisation :
  python -m src.reasoning.simple_search "Who manufactures AMD's chips?"
"""

import json
import sys
from pathlib import Path

import numpy as np

from src.ai_extraction.embedder import embed_query

EMBEDDINGS_FILE = Path("data/processed/embeddings.jsonl")
TOP_K = 3  # nombre de résultats à afficher


def load_chunks() -> tuple[list[dict], np.ndarray]:
    """Charge les morceaux et met tous leurs embeddings dans un tableau numpy."""
    with EMBEDDINGS_FILE.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    vectors = np.array([chunk.pop("embedding") for chunk in chunks])
    return chunks, vectors


def cosine_similarity(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Similarité cosinus entre une question et tous les morceaux à la fois."""
    query = query / np.linalg.norm(query)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors @ query  # un score par morceau


def search(question: str, chunks: list[dict], vectors: np.ndarray, top_k: int = TOP_K):
    """Renvoie les top_k morceaux les plus proches de la question, avec leur score."""
    scores = cosine_similarity(np.array(embed_query(question)), vectors)
    best = np.argsort(scores)[::-1][:top_k]  # indices des meilleurs scores
    return [(chunks[i], float(scores[i])) for i in best]


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Who manufactures AMD's chips?"
    chunks, vectors = load_chunks()

    print(f"Question : {question}\n")
    for rank, (chunk, score) in enumerate(search(question, chunks, vectors), start=1):
        print(f"{rank}. {chunk['chunk_id']}  (score {score:.3f})")
        print(f"   {chunk['company']}, page {chunk['page']}")
        print(f"   {chunk['text'][:250]}...\n")


if __name__ == "__main__":
    main()
