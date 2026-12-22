"""Étape 7 : le reranker (re-classeur).

La recherche hybride trouve les bons morceaux, mais pas toujours en 1re position.
Le reranker relit chaque candidat EN MÊME TEMPS que la question
et donne un score : « ce morceau répond-il vraiment à la question ? ».

  Recherche hybride : 785 morceaux -> 20 candidats   (rapide, approximatif)
  Reranker          : 20 candidats -> nouvel ordre   (lent, précis)

Le modèle est un "cross-encoder" entraîné sur des millions de vraies
questions de recherche (jeu de données MS MARCO). Il tourne en local.

Utilisation :
  python -m src.reasoning.reranker "Who manufactures AMD's chips?"
"""

import sys

from sentence_transformers import CrossEncoder

from src.reasoning.hybrid_search import BM25, hybrid_search
from src.reasoning.simple_search import load_chunks

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 20  # nombre de résultats de la recherche hybride à relire

_model = None


def get_model() -> CrossEncoder:
    """Charge le modèle une seule fois (le premier appel le télécharge)."""
    global _model
    if _model is None:
        _model = CrossEncoder(MODEL_NAME)
    return _model


def rerank(question: str, candidates: list[tuple[dict, float]], top_k: int):
    """Redonne un score à chaque candidat et les trie à nouveau."""
    pairs = [(question, chunk["search_text"]) for chunk, _score in candidates]
    scores = get_model().predict(pairs)  # un score par paire (question, morceau)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [(chunk, float(score)) for (chunk, _old), score in ranked[:top_k]]


def search_and_rerank(question, chunks, vectors, bm25: BM25, top_k: int):
    """Recherche hybride (20 candidats), puis reranking."""
    candidates = hybrid_search(question, chunks, vectors, bm25, CANDIDATES)
    return rerank(question, candidates, top_k)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Who manufactures AMD's chips?"
    chunks, vectors = load_chunks()
    bm25 = BM25(chunks)

    print(f"Question : {question}\n")
    for rank, (chunk, score) in enumerate(search_and_rerank(question, chunks, vectors, bm25, 3), 1):
        print(f"{rank}. {chunk['chunk_id']}  (score reranker {score:.2f})")
        print(f"   {chunk['text'][:250]}...\n")


if __name__ == "__main__":
    main()
