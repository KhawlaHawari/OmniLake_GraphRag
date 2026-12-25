"""Étape 5 : mesurer la qualité de la recherche.

Pour chaque question de test, on connaît une "preuve" : un bout de texte
qui contient la réponse (ex. "Taiwan Semiconductor").
On lance la recherche et on regarde à quelle position arrive
le premier morceau qui contient cette preuve.

Deux scores (de 0 à 1, plus c'est haut, mieux c'est) :
  - Hit@5 : proportion de questions où une bonne page est dans les 5 premiers résultats.
  - MRR   : moyenne de 1/position. 1re place = 1.0, 2e = 0.5, 3e = 0.33...
            Ça récompense les réponses trouvées tout en haut.

Utilisation :
  python -m evaluation.retrieval_eval
"""

import json
from pathlib import Path

from src.reasoning.hybrid_search import BM25, hybrid_search
from src.reasoning.reranker import search_and_rerank
from src.reasoning.simple_search import load_chunks, search
from src.storage import qdrant_store

QUESTIONS_FILE = Path("evaluation/test_questions.json")
MAX_RANK = 20  # au-delà, on considère que la recherche a échoué


def contains_evidence(chunk: dict, test: dict) -> bool:
    """Le morceau contient-il vraiment la preuve de la réponse ?

    Test strict : venir de la bonne page ne suffit pas, le morceau doit
    contenir l'une des phrases-preuves (ex. "Taiwan Semiconductor").
    """
    if chunk["company"] != test["company"]:
        return False
    text = chunk["text"].lower()
    return any(evidence.lower() in text for evidence in test["evidence"])


def find_rank(results: list[tuple[dict, float]], test: dict) -> int | None:
    """Position (1, 2, 3...) du premier résultat qui contient la preuve."""
    for rank, (chunk, _score) in enumerate(results, start=1):
        if contains_evidence(chunk, test):
            return rank
    return None  # pas trouvé dans les MAX_RANK premiers


def evaluate(search_fn) -> dict:
    """Lance toutes les questions avec search_fn et calcule les scores.

    search_fn(question, top_k) doit renvoyer une liste de (morceau, score).
    Comme ça, on pourra tester BM25, l'hybride ou le reranker avec le même script.
    """
    tests = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    ranks = []

    for test in tests:
        rank = find_rank(search_fn(test["question"], MAX_RANK), test)
        ranks.append(rank)
        shown = f"{rank:>2}" if rank else " -"
        print(f"  position {shown} | {test['question']}")

    hit_at_5 = sum(1 for r in ranks if r and r <= 5) / len(ranks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    print(f"\n  Hit@5 = {hit_at_5:.2f}   MRR = {mrr:.2f}   ({len(ranks)} questions)")
    return {"hit@5": hit_at_5, "mrr": mrr}


def main() -> None:
    chunks, vectors = load_chunks()
    bm25 = BM25(chunks)

    methods = {
        "Sens (embeddings)": lambda q, k: search(q, chunks, vectors, k),
        "Qdrant": lambda q, k: qdrant_store.search(q, k),
        "Mots-clés (BM25)": lambda q, k: bm25.search(q, k),
        "Hybride (RRF)": lambda q, k: hybrid_search(q, chunks, vectors, bm25, k),
        "Hybride + reranker": lambda q, k: search_and_rerank(q, chunks, vectors, bm25, k),
    }

    summary = {}
    for name, search_fn in methods.items():
        print(f"\n=== {name} ===")
        summary[name] = evaluate(search_fn)

    print("\n=== Résumé ===")
    for name, scores in summary.items():
        print(f"  {name:<20} Hit@5 = {scores['hit@5']:.2f}   MRR = {scores['mrr']:.2f}")


if __name__ == "__main__":
    main()
