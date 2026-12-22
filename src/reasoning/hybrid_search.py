"""Étape 6 : recherche par mots-clés (BM25) + recherche hybride.

BM25 donne un score à chaque morceau selon les MOTS qu'il partage avec la question :
  - un mot rare (ex. "TSMC", "Hynix") compte beaucoup ;
  - un mot fréquent (ex. "company") compte peu ;
  - répéter un mot aide, mais de moins en moins (saturation, paramètre K1) ;
  - un morceau long est un peu pénalisé (paramètre B).

La recherche hybride combine les deux classements (sens + mots-clés)
avec la Reciprocal Rank Fusion (RRF) :
  score(morceau) = 1/(60 + position sens) + 1/(60 + position BM25)
Un morceau bien classé par les DEUX méthodes arrive en tête.

Utilisation :
  python -m src.reasoning.hybrid_search "Which companies supply memory to NVIDIA?"
"""

import math
import re
import sys
from collections import Counter

from src.reasoning.simple_search import load_chunks, search as dense_search

K1 = 1.5     # saturation : à partir de combien de répétitions un mot n'aide plus
B = 0.75     # pénalité pour les morceaux longs (0 = aucune, 1 = forte)
RRF_K = 60   # constante classique de la RRF
CANDIDATES = 50  # nombre de résultats pris dans chaque méthode avant la fusion

# Mots trop courants pour aider à chercher
STOPWORDS = set("""a an and are as at be by did do does for from has have how in is it its
of on or our that the their this to was we were what when which who with""".split())


def tokenize(text: str) -> list[str]:
    """Met en minuscules, garde les mots et les nombres, enlève les mots vides."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


class BM25:
    """Index BM25 construit une fois sur tous les morceaux."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.docs = [Counter(tokenize(c["search_text"])) for c in chunks]  # mot -> nombre
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / len(self.lengths)

        # IDF : un mot présent dans peu de morceaux a un poids élevé
        n = len(self.docs)
        doc_freq = Counter(word for d in self.docs for word in d)
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def score(self, query_words: list[str], i: int) -> float:
        doc, length = self.docs[i], self.lengths[i]
        total = 0.0
        for word in query_words:
            tf = doc.get(word, 0)  # combien de fois le mot est dans le morceau
            if tf:
                norm = K1 * (1 - B + B * length / self.avg_length)
                total += self.idf[word] * tf * (K1 + 1) / (tf + norm)
        return total

    def search(self, question: str, top_k: int) -> list[tuple[dict, float]]:
        words = tokenize(question)
        scores = [(i, self.score(words, i)) for i in range(len(self.docs))]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [(self.chunks[i], s) for i, s in scores[:top_k]]


def hybrid_search(question, chunks, vectors, bm25: BM25, top_k: int):
    """Fusionne les classements « sens » et « mots-clés » avec la RRF."""
    fused: dict[str, float] = {}
    by_id = {}

    for results in (dense_search(question, chunks, vectors, CANDIDATES),
                    bm25.search(question, CANDIDATES)):
        for rank, (chunk, _score) in enumerate(results, start=1):
            cid = chunk["chunk_id"]
            fused[cid] = fused.get(cid, 0.0) + 1 / (RRF_K + rank)
            by_id[cid] = chunk

    best = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [(by_id[cid], score) for cid, score in best]


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Which companies supply memory to NVIDIA?"
    chunks, vectors = load_chunks()
    bm25 = BM25(chunks)

    print(f"Question : {question}\n")
    for rank, (chunk, score) in enumerate(hybrid_search(question, chunks, vectors, bm25, 3), 1):
        print(f"{rank}. {chunk['chunk_id']}  (score RRF {score:.4f})")
        print(f"   {chunk['text'][:250]}...\n")


if __name__ == "__main__":
    main()
