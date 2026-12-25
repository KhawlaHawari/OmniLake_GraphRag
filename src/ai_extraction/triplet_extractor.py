"""Étape 10 (partie 2) : extraire les relations entre entreprises.

Llama lit un morceau et en sort des "triplets" (sujet, relation, objet) :
    ("AMD", "MANUFACTURED_BY", "TSMC")

Ces triplets deviendront les flèches du graphe Neo4j.

Trois précautions, car un petit modèle se trompe parfois :
  1. On ne lit que les morceaux qui parlent de relations ET nomment une autre entreprise
     (54 morceaux au lieu de 1 089 : ~30 min au lieu de ~10 h).
  2. Liste FERMÉE de relations : Llama doit choisir parmi 6 types, il ne peut pas en inventer.
  3. Vérifications, sinon le triplet est rejeté (contre les inventions) :
     - l'entreprise citée doit vraiment apparaître dans le texte du morceau ;
     - le sujet doit être l'entreprise du rapport (un 10-K décrit SES relations).

Les noms sont "résolus" : "Taiwan Semiconductor Manufacturing Company Limited",
"TSMC" -> un seul nœud "TSMC". Sinon le graphe aurait des doublons.

Le travail est enregistré au fur et à mesure : si c'est interrompu (veille du PC),
on relance et ça reprend là où ça s'était arrêté.

Entrée  : data/processed/chunks.jsonl
Sortie  : data/processed/triplets.jsonl  (une ligne par morceau lu)

Utilisation :
  python -m src.ai_extraction.triplet_extractor
"""

import json
import re
from pathlib import Path

import ollama

CHUNKS_FILE = Path("data/processed/chunks.jsonl")
TRIPLETS_FILE = Path("data/processed/triplets.jsonl")
MODEL = "llama3.2:3b"

# Limites de sécurité (ajoutées après un blocage d'une heure, PC mis en veille) :
#   - timeout     : si Ollama ne répond pas en 3 min, on abandonne ce morceau ;
#   - num_predict : la réponse ne peut pas dépasser 600 tokens (évite une réponse sans fin).
TIMEOUT_SECONDS = 180
MAX_ANSWER_TOKENS = 600
client = ollama.Client(timeout=TIMEOUT_SECONDS)

RELATIONS = {
    "MANUFACTURED_BY": "the subject's chips or wafers are produced by the object (a foundry or manufacturer)",
    "SUPPLIED_BY": "the subject buys components, memory, packaging or services from the object",
    "COMPETES_WITH": "the subject competes with the object",
    "ACQUIRED": "the subject acquired or bought the object",
    "PARTNERS_WITH": "the subject has a partnership, joint venture or agreement with the object",
    "HAS_CUSTOMER": "the object buys the subject's products",
}

# --- Choix des morceaux à lire -------------------------------------------------
RELATION_WORDS = re.compile(
    r"(?i)supplier|supplies|foundr|manufactur|wafer|compet|customer|acquir|acquisition"
    r"|partner|joint venture|purchase .{0,20}from|rely on|utilize"
)
COMPANY_NAMES = re.compile(
    r"\b[A-Z][\w&.'-]+(?: [A-Z][\w&.'-]+)*,? (?:Inc\.|Corporation|Co\., Ltd\.|Ltd\.|Limited|LLC|N\.V\.|plc)"
    r"|TSMC|Samsung|SK Hynix|Micron|GLOBALFOUNDRIES|Intel\b|Microsoft|Amazon|Google|Alphabet"
    r"|Meta\b|Oracle|Dell\b|ZT Systems|UMC\b|Broadcom|Qualcomm|OpenAI|Groq|Nvidia|NVIDIA|AMD\b"
    r"|Apple|Foxconn|Hon Hai|Wistron|Lenovo|Supermicro"
)
SELF_NAMES = {
    "AMD": {"AMD", "Advanced Micro Devices, Inc."},
    "NVIDIA": {"NVIDIA", "Nvidia", "NVIDIA Corporation", "Nvidia Corporation"},
}


def is_relevant(chunk: dict) -> bool:
    """Le morceau parle-t-il d'une relation ET nomme-t-il une AUTRE entreprise ?"""
    if not RELATION_WORDS.search(chunk["text"]):
        return False
    names = {m.group(0) for m in COMPANY_NAMES.finditer(chunk["text"])}
    return bool(names - SELF_NAMES[chunk["company"]])


# --- Résolution des noms (entity resolution) -----------------------------------
LEGAL_SUFFIX = re.compile(
    r",?\s+(Inc\.?|Incorporated|Corporation|Corp\.?|Co\.,? Ltd\.?|Ltd\.?|Limited|LLC|N\.V\.?|plc)$", re.I
)
PARENTHESES = re.compile(r"\s*\(([^)]*)\)\s*")  # "Taiwan Semiconductor ... (TSMC)"
ALIASES = {
    "taiwan semiconductor manufacturing company": "TSMC", "tsmc": "TSMC",
    "samsung electronics": "Samsung", "samsung": "Samsung",
    "sk hynix": "SK Hynix", "micron technology": "Micron", "micron": "Micron",
    "globalfoundries": "GlobalFoundries", "gf": "GlobalFoundries",
    "united microelectronics": "UMC", "umc": "UMC",
    "nvidia": "NVIDIA", "advanced micro devices": "AMD", "amd": "AMD",
    "intel": "Intel", "microsoft": "Microsoft", "zt systems": "ZT Systems",
    "zt group int'l": "ZT Systems", "openai": "OpenAI", "openai opco": "OpenAI",
}
SELF_WORDS = {"we", "us", "our", "the company", "company"}


def normalize(name: str, chunk_company: str) -> str:
    """Donne un nom unique à chaque entreprise ("Intel Corporation" -> "Intel")."""
    name = name.strip().strip(".")
    if name.lower() in SELF_WORDS:
        return chunk_company  # "we" dans le rapport d'AMD = AMD

    # "Taiwan Semiconductor Manufacturing Company Limited (TSMC)" : on essaie aussi "TSMC"
    inside = PARENTHESES.search(name)
    if inside and inside.group(1).lower() in ALIASES:
        return ALIASES[inside.group(1).lower()]
    name = PARENTHESES.sub(" ", name).strip()

    short = LEGAL_SUFFIX.sub("", name).strip()
    return ALIASES.get(short.lower(), short)


def appears_in(raw_name: str, normalized: str, text: str, chunk_company: str) -> bool:
    """L'entreprise apparaît-elle vraiment dans le texte ? (anti-invention)"""
    if normalized == chunk_company:
        return True
    text = text.lower()
    candidates = {raw_name, normalized, LEGAL_SUFFIX.sub("", raw_name)}
    candidates |= {alias for alias, target in ALIASES.items() if target == normalized}
    return any(len(c) > 1 and c.lower() in text for c in candidates)


# --- Appel à Llama ---------------------------------------------------------------
def build_prompt(chunk: dict) -> str:
    relations = "\n".join(f"- {name}: {meaning}" for name, meaning in RELATIONS.items())
    return f"""Extract business relationships between companies from this text.
The text comes from the 10-K annual report of {chunk['company']}. "We", "our" and "us" mean {chunk['company']}.

Allowed relations (use ONLY these exact names):
{relations}

Rules:
- Only extract relationships clearly stated in the text. Do not guess.
- Subject and object must be company names. Use "{chunk['company']}" for "we".
- Return JSON: {{"relations": [{{"subject": "...", "relation": "...", "object": "..."}}]}}
- If there is no relationship, return {{"relations": []}}

Text:
{chunk['text']}"""


def extract(chunk: dict) -> list[dict]:
    """Demande les triplets à Llama, puis garde seulement ceux qui sont valides."""
    response = client.chat(
        model=MODEL,
        messages=[{"role": "user", "content": build_prompt(chunk)}],
        format="json",                 # force une réponse en JSON valide
        options={"temperature": 0, "num_predict": MAX_ANSWER_TOKENS},
    )
    try:
        raw = json.loads(response["message"]["content"]).get("relations", [])
    except (json.JSONDecodeError, AttributeError):
        return []

    company = chunk["company"]
    triplets = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        relation = str(item.get("relation", "")).upper().replace(" ", "_")
        raw_subject, raw_object = str(item.get("subject", "")), str(item.get("object", ""))
        subject = normalize(raw_subject, company)
        obj = normalize(raw_object, company)

        # Dans un 10-K, l'entreprise décrit SES relations : le sujet doit être elle.
        # "Intel COMPETES_WITH AMD" (dans le rapport d'AMD) devient "AMD COMPETES_WITH Intel".
        if relation == "COMPETES_WITH" and obj == company:
            subject, obj, raw_subject, raw_object = obj, subject, raw_object, raw_subject
        if subject != company:
            continue  # ex. "Intel MANUFACTURED_BY AMD" : rejeté

        triplet = {"subject": subject, "relation": relation, "object": obj}
        if (relation in RELATIONS and obj and subject != obj and triplet not in triplets
                and appears_in(raw_object, obj, chunk["text"], company)):
            triplets.append(triplet)
    return triplets


def main() -> None:
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        chunks = [c for c in map(json.loads, f) if is_relevant(c)]

    done = set()
    if TRIPLETS_FILE.exists():  # reprise après une interruption
        with TRIPLETS_FILE.open(encoding="utf-8") as f:
            done = {json.loads(line)["chunk_id"] for line in f}

    todo = [c for c in chunks if c["chunk_id"] not in done]
    print(f"{len(chunks)} morceaux à lire, {len(done)} déjà faits, {len(todo)} restants")

    with TRIPLETS_FILE.open("a", encoding="utf-8") as f:
        for n, chunk in enumerate(todo, start=1):
            try:
                triplets = extract(chunk)
            except Exception as error:  # timeout, Ollama arrêté...
                # On n'écrit rien : ce morceau sera réessayé au prochain lancement.
                print(f"[{n}/{len(todo)}] {chunk['chunk_id']}: ERREUR ({type(error).__name__}), sera réessayé")
                continue
            f.write(json.dumps({
                "chunk_id": chunk["chunk_id"], "company": chunk["company"],
                "page": chunk["page"], "source_file": chunk["source_file"],
                "triplets": triplets,
            }, ensure_ascii=False) + "\n")
            f.flush()  # écrit tout de suite sur le disque
            found = ", ".join(f"{t['subject']} -{t['relation']}-> {t['object']}" for t in triplets)
            print(f"[{n}/{len(todo)}] {chunk['chunk_id']}: {found or '(rien)'}")

    print(f"Triplets enregistrés dans {TRIPLETS_FILE}")


if __name__ == "__main__":
    main()
