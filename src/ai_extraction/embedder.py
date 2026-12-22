"""Étape 3 : transformer chaque morceau de texte en embedding.

Un embedding est une liste de 768 nombres qui représente le SENS d'un texte.
Deux textes qui veulent dire la même chose ont des nombres proches,
même s'ils n'utilisent pas les mêmes mots.

Le calcul est fait par le modèle "nomic-embed-text", qui tourne en local
grâce à Ollama.

Entrée  : data/processed/chunks.jsonl
Sortie  : data/processed/embeddings.jsonl  (chaque morceau + son embedding)
"""

import json
import sys
from pathlib import Path

import ollama

CHUNKS_FILE = Path("data/processed/chunks.jsonl")
EMBEDDINGS_FILE = Path("data/processed/embeddings.jsonl")

MODEL = "nomic-embed-text"
BATCH_SIZE = 32  # on envoie 32 morceaux à la fois à Ollama (plus rapide)

# nomic-embed-text a besoin d'un préfixe qui dit s'il s'agit
# d'un document à ranger ou d'une question à chercher.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Calcule les embeddings d'une liste de morceaux de texte."""
    response = ollama.embed(model=MODEL, input=[DOCUMENT_PREFIX + t for t in texts])
    return response["embeddings"]


def embed_query(question: str) -> list[float]:
    """Calcule l'embedding d'une question (servira à l'étape de recherche)."""
    response = ollama.embed(model=MODEL, input=QUERY_PREFIX + question)
    return response["embeddings"][0]


def main() -> None:
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    try:
        ollama.show(MODEL)  # vérifie qu'Ollama tourne et que le modèle est là
    except Exception as error:
        sys.exit(f"Ollama ou le modèle '{MODEL}' est introuvable : {error}\n"
                 f"Lance Ollama puis : ollama pull {MODEL}")

    with EMBEDDINGS_FILE.open("w", encoding="utf-8") as f:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start:start + BATCH_SIZE]
            # search_text = en-tête (entreprise, page) + texte du morceau
            vectors = embed_documents([chunk["search_text"] for chunk in batch])

            for chunk, vector in zip(batch, vectors):
                chunk["embedding"] = vector
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

            print(f"{start + len(batch)}/{len(chunks)} morceaux traités")

    print(f"Embeddings enregistrés dans {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    main()
