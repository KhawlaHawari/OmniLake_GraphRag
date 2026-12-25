"""Étape 10 (partie 3) : ranger les relations dans Neo4j et interroger le graphe.

Chaque triplet (AMD, MANUFACTURED_BY, TSMC) devient :
  - deux nœuds   : (:Company {name: "AMD"})  et  (:Company {name: "TSMC"})
  - une flèche   : -[:MANUFACTURED_BY {page, chunk_id, source_file}]->

La flèche garde sa SOURCE (page, morceau) : chaque fait du graphe reste vérifiable.

MERGE = "crée seulement si ça n'existe pas encore" : pas de doublons,
même si le même fait est trouvé dans plusieurs morceaux.

Utilisation :
  python -m src.storage.neo4j_store            # charge le graphe et affiche des exemples
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

from src.ai_extraction.triplet_extractor import RELATIONS

# Relations confirmées par la 2e passe (triplet_verifier) ; sinon les relations brutes
VERIFIED_FILE = Path("data/processed/triplets_verified.jsonl")
TRIPLETS_FILE = VERIFIED_FILE if VERIFIED_FILE.exists() else Path("data/processed/triplets.jsonl")
NEO4J_URL = "bolt://localhost:7687"

load_dotenv()  # lit NEO4J_USER et NEO4J_PASSWORD dans le fichier .env


def get_driver():
    return GraphDatabase.driver(NEO4J_URL, auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))


def load_graph() -> None:
    """Vide le graphe puis y range tous les triplets."""
    with TRIPLETS_FILE.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    with get_driver() as driver:
        driver.execute_query("MATCH (n) DETACH DELETE n")  # on repart de zéro
        driver.execute_query(
            "CREATE CONSTRAINT company_name IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE"
        )

        count = 0
        for row in rows:
            for t in row["triplets"]:
                # Cypher ne permet pas de passer le TYPE de flèche en paramètre,
                # donc on l'écrit dans la requête — seulement s'il est dans notre liste fermée.
                if t["relation"] not in RELATIONS:
                    continue
                driver.execute_query(
                    f"""
                    MERGE (a:Company {{name: $subject}})
                    MERGE (b:Company {{name: $object}})
                    MERGE (a)-[r:{t['relation']} {{chunk_id: $chunk_id}}]->(b)
                    SET r.page = $page, r.source_file = $source_file
                    """,
                    subject=t["subject"], object=t["object"],
                    chunk_id=row["chunk_id"], page=row["page"], source_file=row["source_file"],
                )
                count += 1

        nodes = driver.execute_query("MATCH (c:Company) RETURN count(c) AS n").records[0]["n"]
        rels = driver.execute_query("MATCH ()-[r]->() RETURN count(r) AS n").records[0]["n"]
    print(f"{count} triplets chargés -> {nodes} entreprises, {rels} relations dans Neo4j")


def shared_neighbors(company_a: str, company_b: str, relation: str) -> list[dict]:
    """Question multi-sauts : quelles entreprises sont reliées à A ET à B par `relation` ?

    Ex. shared_neighbors("NVIDIA", "AMD", "MANUFACTURED_BY") -> TSMC
    """
    if relation not in RELATIONS:
        raise ValueError(f"Relation inconnue : {relation}")
    query = f"""
        MATCH (a:Company {{name: $a}})-[ra:{relation}]->(x:Company)<-[rb:{relation}]-(b:Company {{name: $b}})
        RETURN x.name AS company,
               collect(DISTINCT ra.page) AS pages_a,
               collect(DISTINCT rb.page) AS pages_b
    """
    with get_driver() as driver:
        records = driver.execute_query(query, a=company_a, b=company_b).records
    return [dict(r) for r in records]


def neighbors(company: str) -> list[dict]:
    """Toutes les relations d'une entreprise, avec leur source."""
    query = """
        MATCH (a:Company {name: $name})-[r]->(b:Company)
        RETURN type(r) AS relation, b.name AS company, collect(DISTINCT r.page) AS pages
        ORDER BY relation, company
    """
    with get_driver() as driver:
        records = driver.execute_query(query, name=company).records
    return [dict(r) for r in records]


def main() -> None:
    load_graph()

    for company in ("NVIDIA", "AMD"):
        print(f"\nRelations de {company} :")
        for r in neighbors(company):
            print(f"  {company} -{r['relation']}-> {r['company']}   (pages {r['pages']})")

    print("\nQuestion multi-sauts : quel fabricant NVIDIA et AMD ont-ils en commun ?")
    for r in shared_neighbors("NVIDIA", "AMD", "MANUFACTURED_BY"):
        print(f"  {r['company']}  (NVIDIA pages {r['pages_a']}, AMD pages {r['pages_b']})")


if __name__ == "__main__":
    main()
