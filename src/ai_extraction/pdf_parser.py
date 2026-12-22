"""Étape 1 : lire les rapports PDF page par page.

Pour chaque page, on garde :
  - le texte
  - l'entreprise et le nom du fichier
  - le numéro de page (pour pouvoir citer la source plus tard)

Le résultat est enregistré dans data/processed/pages.jsonl
(un fichier où chaque ligne est une page au format JSON).
"""

import json
from pathlib import Path

import pdfplumber

RAW_DIR = Path("data/raw")
OUTPUT_FILE = Path("data/processed/pages.jsonl")


def read_pdf(pdf_path: Path) -> list[dict]:
    """Ouvre un PDF et renvoie une liste : une entrée par page."""
    company = pdf_path.stem.split("_")[0].upper()  # "nvidia_10k" -> "NVIDIA"
    pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""  # une page vide renvoie None
            text = text.strip()
            if not text:
                continue  # on ignore les pages sans texte

            pages.append({
                "company": company,
                "source_file": pdf_path.name,
                "page": number,
                "text": text,
            })

    return pages


def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    all_pages = []

    for pdf_path in sorted(RAW_DIR.glob("*.pdf")):
        pages = read_pdf(pdf_path)
        print(f"{pdf_path.name}: {len(pages)} pages lues")
        all_pages.extend(pages)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for page in all_pages:
            f.write(json.dumps(page, ensure_ascii=False) + "\n")

    print(f"Total : {len(all_pages)} pages enregistrées dans {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
