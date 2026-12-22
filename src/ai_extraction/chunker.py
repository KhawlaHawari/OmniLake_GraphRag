"""Étape 2 : découper chaque page en petits morceaux ("chunks").

Pourquoi ? Une page parle de plusieurs sujets. Un petit morceau parle
d'un seul sujet, donc la recherche trouvera plus précisément la bonne réponse.

Version 2 (après l'évaluation de l'étape 7) :
  - on coupe ENTRE LES PHRASES, jamais au milieu ;
  - chaque morceau reçoit un en-tête "AMD 10-K annual report, page 17:"
    car le texte dit souvent "we" / "our" sans jamais nommer l'entreprise.

Chaque morceau a deux textes :
  - "text"        : le texte original (pour citer et vérifier la réponse) ;
  - "search_text" : en-tête + texte (utilisé par la recherche).

Entrée  : data/processed/pages.jsonl   (une ligne = une page)
Sortie  : data/processed/chunks.jsonl  (une ligne = un morceau)
"""

import json
import re
from pathlib import Path

PAGES_FILE = Path("data/processed/pages.jsonl")
CHUNKS_FILE = Path("data/processed/chunks.jsonl")

MAX_WORDS = 150        # taille maximale d'un morceau
OVERLAP_SENTENCES = 1  # on répète la dernière phrase au début du morceau suivant
MIN_WORDS = 15         # on jette les morceaux presque vides

# Lignes répétées en haut des pages, qui n'apportent rien
NOISE_LINES = {"Table of Contents"}

# Une fin de phrase : . ! ou ? suivi d'un espace et d'une majuscule (ou parenthèse)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"“])")


def clean_text(text: str) -> str:
    """Enlève les lignes inutiles et les espaces en trop."""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line and line not in NOISE_LINES]
    return " ".join(lines)


def split_sentences(text: str) -> list[str]:
    """Coupe en phrases. Une "phrase" trop longue (ex. un tableau) est recoupée en mots."""
    sentences = []
    for sentence in SENTENCE_END.split(text):
        words = sentence.split()
        for start in range(0, len(words), MAX_WORDS):
            sentences.append(" ".join(words[start:start + MAX_WORDS]))
    return sentences


def split_into_chunks(text: str) -> list[str]:
    """Regroupe des phrases entières jusqu'à MAX_WORDS mots par morceau."""
    chunks, current = [], []

    for sentence in split_sentences(text):
        current_words = sum(len(s.split()) for s in current)
        if current and current_words + len(sentence.split()) > MAX_WORDS:
            chunks.append(" ".join(current))
            current = current[-OVERLAP_SENTENCES:]  # chevauchement d'une phrase
            if sum(len(s.split()) for s in current) + len(sentence.split()) > MAX_WORDS:
                current = []  # la phrase répétée + la nouvelle ne tiennent pas ensemble
        current.append(sentence)

    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if len(c.split()) >= MIN_WORDS]


def main() -> None:
    all_chunks = []

    with PAGES_FILE.open(encoding="utf-8") as f:
        for line in f:
            page = json.loads(line)
            text = clean_text(page["text"])
            header = f"{page['company']} 10-K annual report, page {page['page']}:"

            for number, chunk_text in enumerate(split_into_chunks(text), start=1):
                all_chunks.append({
                    # un identifiant unique, par ex. "AMD-p17-c2"
                    "chunk_id": f"{page['company']}-p{page['page']}-c{number}",
                    "company": page["company"],
                    "source_file": page["source_file"],
                    "page": page["page"],
                    "text": chunk_text,
                    "search_text": f"{header} {chunk_text}",
                })

    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"{len(all_chunks)} morceaux enregistrés dans {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
