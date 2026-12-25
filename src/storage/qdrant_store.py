"""Étape 9 : ranger les embeddings dans Qdrant (base de données vectorielle).

Avant : on relisait embeddings.jsonl et on comparait avec numpy à chaque question.
Maintenant : Qdrant garde les vecteurs et fait la recherche lui-même,
avec un index (HNSW) qui reste rapide même avec des millions de morceaux.

Vocabulaire Qdrant :
  - collection : l'équivalent d'une table
  - point      : un morceau = un id + un vecteur + un "payload" (les infos du morceau)

Utilisation :
  python -m src.storage.qdrant_store            # crée la collection et range les morceaux
"""

import json
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.ai_extraction.embedder import embed_query

EMBEDDINGS_FILE = Path("data/processed/embeddings.jsonl")
QDRANT_URL = "http://localhost:6333"
COLLECTION = "sec_10k_chunks"
VECTOR_SIZE = 768   # taille des embeddings de nomic-embed-text
BATCH_SIZE = 256    # nombre de points envoyés à la fois


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def index_chunks() -> None:
    """(Re)crée la collection et y range tous les morceaux."""
    client = get_client()

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)  # on repart de zéro à chaque fois
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

    with EMBEDDINGS_FILE.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    points = [
        PointStruct(id=i, vector=row.pop("embedding"), payload=row)
        for i, row in enumerate(rows)
    ]
    for start in range(0, len(points), BATCH_SIZE):
        client.upsert(COLLECTION, points=points[start:start + BATCH_SIZE])

    print(f"{client.count(COLLECTION).count} morceaux rangés dans Qdrant ({COLLECTION})")


def search(question: str, top_k: int = 5) -> list[tuple[dict, float]]:
    """Recherche par le sens dans Qdrant. Même format que simple_search.search."""
    hits = get_client().query_points(
        COLLECTION,
        query=embed_query(question),
        limit=top_k,
        with_payload=True,
    ).points
    return [(hit.payload, hit.score) for hit in hits]


if __name__ == "__main__":
    index_chunks()