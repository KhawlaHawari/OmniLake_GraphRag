"""Étape 10 (partie 4) : vérifier chaque relation extraite.

Problème : à l'extraction, Llama trouve les bons NOMS mais se trompe souvent
de TYPE de relation (ex. "NVIDIA MANUFACTURED_BY Tesla" alors que Tesla
est cité comme concurrent).

Deux méthodes de vérification ont été testées sur 16 relations dont on connaît
la bonne réponse (8 vraies, 8 fausses) :

  méthode           vraies gardées   fausses retirées
  aucune                 8/8              0/8
  "llm"  (oui/non)       4/8              8/8     très prudente : jette la moitié des vrais faits
  "sentence" (mots)      7/8              5/8     généreuse : garde presque tous les vrais faits

C'est le compromis PRÉCISION (les faits gardés sont-ils justes ?)
contre RAPPEL (a-t-on gardé tous les vrais faits ?).
Par défaut on utilise "sentence" : sinon le graphe perd NVIDIA -> TSMC
et ne peut plus répondre à la question multi-sauts.

Méthode "sentence" : on cherche la PHRASE du texte qui contient l'entreprise citée,
et on vérifie qu'elle contient des mots qui correspondent à la relation
(ex. "foundry", "wafer" pour MANUFACTURED_BY) et pas de mots contraires
(ex. "competitor"). Rapide (quelques secondes pour tout), sans modèle d'IA.

Méthode "llm" : on repose à Llama UNE question fermée avec le texte source :
    "Does the text say that Tesla manufactures chips for NVIDIA?"  -> "no"

Entrée  : data/processed/triplets.jsonl
Sortie  : data/processed/triplets_verified.jsonl  (même format, + les relations rejetées)

Utilisation :
  python -m src.ai_extraction.triplet_verifier            # méthode "sentence"
  python -m src.ai_extraction.triplet_verifier llm        # méthode "llm" (~30 min)
"""

import json
import re
import sys
from pathlib import Path

import ollama

from src.ai_extraction.triplet_extractor import ALIASES, LEGAL_SUFFIX, MODEL, TIMEOUT_SECONDS

CHUNKS_FILE = Path("data/processed/chunks.jsonl")
TRIPLETS_FILE = Path("data/processed/triplets.jsonl")
VERIFIED_FILE = Path("data/processed/triplets_verified.jsonl")


# --- Méthode "sentence" : mots-indices dans la phrase ---------------------------
# Pour chaque relation : (mots qui la confirment, mots qui la contredisent)
CUES = {
    "MANUFACTURED_BY": (r"foundr|wafer|fabricat|manufactur|assembl|produc", r"compet"),
    "SUPPLIED_BY": (r"suppl|purchas|buy|memory|vendor|sourc", r"compet"),
    "COMPETES_WITH": (r"compet|rival", None),
    "ACQUIRED": (r"acqui|bought", r"\bsale\b|\bsold\b|divest|\bsell"),
    "PARTNERS_WITH": (r"partner|collaborat|joint venture|agreement|alliance", r"compet"),
    "HAS_CUSTOMER": (r"customer|sell to|sales to|sold to", r"compet|foundr|wafer|suppl"),
}
SENTENCE_END = re.compile(r"(?<=[.;])\s+")


def name_variants(company: str) -> list[str]:
    """Les façons dont une entreprise peut être écrite ("TSMC", "Taiwan Semiconductor...")."""
    variants = {company, LEGAL_SUFFIX.sub("", company)}
    variants |= {alias for alias, target in ALIASES.items() if target == company}
    return [v for v in variants if len(v) > 1]


def verify_by_sentence(triplet: dict, text: str) -> bool:
    """True si une phrase cite l'entreprise ET contient un mot qui confirme la relation."""
    confirm, contradict = CUES[triplet["relation"]]
    names = [n.lower() for n in name_variants(triplet["object"])]

    for sentence in SENTENCE_END.split(text):
        if not any(name in sentence.lower() for name in names):
            continue
        if re.search(confirm, sentence, re.I) and not (contradict and re.search(contradict, sentence, re.I)):
            return True
    return False


# --- Méthode "llm" : question oui/non à Llama ------------------------------------
client = ollama.Client(timeout=TIMEOUT_SECONDS)

QUESTIONS = {
    "MANUFACTURED_BY": "Does the text say that {o} manufactures, fabricates or assembles chips, wafers or products for {s}?",
    "SUPPLIED_BY": "Does the text say that {s} buys components, memory, materials or services from {o}?",
    "COMPETES_WITH": "Does the text say that {o} is a competitor of {s}?",
    "ACQUIRED": "Does the text say that {s} acquired (bought) {o}?",
    "PARTNERS_WITH": "Does the text say that {s} has a partnership, collaboration, joint venture or agreement with {o}?",
    "HAS_CUSTOMER": "Does the text say that {o} is a customer that buys products from {s}?",
}


def verify_by_llm(triplet: dict, text: str) -> bool:
    """Pose la question oui/non à Llama. True = la relation est confirmée par le texte."""
    question = QUESTIONS[triplet["relation"]].format(s=triplet["subject"], o=triplet["object"])
    prompt = f"""Read the text and answer the question with "yes" or "no".
Answer "yes" only if the text clearly states it. If the company is mentioned in a different role
(for example as a competitor instead of a supplier), answer "no".
In the text, "we", "our" and "us" mean {triplet['subject']}.

Text:
{text}

Question: {question}

Return JSON: {{"answer": "yes"}} or {{"answer": "no"}}"""

    response = client.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0, "num_predict": 20},  # la réponse est très courte
    )
    try:
        answer = json.loads(response["message"]["content"]).get("answer", "")
    except (json.JSONDecodeError, AttributeError):
        return False  # réponse illisible : dans le doute, on rejette
    return str(answer).strip().lower() == "yes"


METHODS = {"sentence": verify_by_sentence, "llm": verify_by_llm}


def main() -> None:
    method = sys.argv[1] if len(sys.argv) > 1 else "sentence"
    verify = METHODS[method]

    with CHUNKS_FILE.open(encoding="utf-8") as f:
        texts = {c["chunk_id"]: c["text"] for c in map(json.loads, f)}
    with TRIPLETS_FILE.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    print(f"Méthode : {method} — {sum(len(r['triplets']) for r in rows)} relations à vérifier")

    kept = rejected = 0
    with VERIFIED_FILE.open("w", encoding="utf-8") as f:  # on refait tout à chaque fois
        for row in rows:
            text = texts[row["chunk_id"]]
            results = [(t, verify(t, text)) for t in row["triplets"]]

            row["triplets"] = [t for t, ok in results if ok]
            row["rejected"] = [t for t, ok in results if not ok]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

            kept += len(row["triplets"])
            rejected += len(row["rejected"])

    print(f"Gardées : {kept}   Rejetées : {rejected}   -> {VERIFIED_FILE}")


if __name__ == "__main__":
    main()
