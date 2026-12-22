"""Étape 8 : le RAG complet — chercher, puis faire écrire la réponse par Llama.

  1. RETRIEVAL   : la recherche par le sens trouve les 5 meilleures fiches.
  2. AUGMENTED   : on met ces fiches dans le message envoyé au modèle,
                   numérotées [1], [2]... avec leur entreprise et leur page.
  3. GENERATION  : llama3.2:3b écrit la réponse en citant ses sources [1], [2]...

Règles données au modèle :
  - répondre UNIQUEMENT avec les sources fournies (pas de mémoire) ;
  - citer la source de chaque information ;
  - dire "I don't know" si la réponse n'est pas dans les sources.

Utilisation :
  python -m src.reasoning.generator "Who manufactures AMD's chips?"
"""

import sys

import ollama

from src.reasoning.simple_search import load_chunks, search

MODEL = "llama3.2:3b"
TOP_K = 5  # nombre de fiches données au modèle

SYSTEM_PROMPT = """You are a financial analyst assistant answering questions about
SEC 10-K annual reports.

Rules:
- Use ONLY the numbered sources below. Do not use your own knowledge.
- After each fact, cite its source number in brackets, for example [1] or [2][3].
- If the sources do not contain the answer, reply exactly: "I don't know based on the provided reports."
- Be short and precise. Copy numbers exactly as written in the sources."""


def build_context(results: list[tuple[dict, float]]) -> str:
    """Met les fiches trouvées sous forme de sources numérotées."""
    blocks = []
    for number, (chunk, _score) in enumerate(results, start=1):
        blocks.append(f"[{number}] ({chunk['company']} 10-K, page {chunk['page']})\n{chunk['text']}")
    return "\n\n".join(blocks)


def answer(question: str, chunks: list[dict], vectors) -> tuple[str, list[tuple[dict, float]]]:
    """Cherche les fiches utiles, puis demande à Llama d'écrire la réponse."""
    results = search(question, chunks, vectors, TOP_K)
    user_message = f"Sources:\n\n{build_context(results)}\n\nQuestion: {question}"

    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        options={"temperature": 0},  # 0 = réponses stables, pas de "créativité"
    )
    return response["message"]["content"], results


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Who manufactures AMD's chips?"
    chunks, vectors = load_chunks()

    text, results = answer(question, chunks, vectors)

    print(f"Question : {question}\n")
    print(f"Réponse :\n{text}\n")
    print("Sources :")
    for number, (chunk, _score) in enumerate(results, start=1):
        print(f"  [{number}] {chunk['company']} 10-K, page {chunk['page']} ({chunk['chunk_id']})")


if __name__ == "__main__":
    main()
