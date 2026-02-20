#!/usr/bin/env python3
"""
Mem0 Entity Graph Tool

Commands:
  fetch   Pull memories from mem0, extract entities & relations with spaCy,
          save to graph.json.
  serve   Serve the interactive graph at http://localhost:8080

Setup:
  uv venv --python 3.12
  uv pip install -r requirements.txt
  uv pip install "en-core-web-lg @ https://github.com/explosion/spacy-models/\
releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl"

Usage:
  uv run main.py fetch [--user USER_ID]
  uv run main.py serve [--port 8080]
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
import spacy
from dotenv import load_dotenv

load_dotenv()

API_BASE   = "https://api.mem0.ai"
GRAPH_FILE = Path(__file__).parent / "graph.json"
HTML_FILE  = Path(__file__).parent / "graph.html"

# Standard NER labels
NER_LABELS = {
    "PERSON", "ORG", "GPE", "LOC", "FAC",
    "PRODUCT", "EVENT", "WORK_OF_ART",
}

# Tokens/phrases that represent the mem0 user — skip as graph nodes
_USER_TOKENS = {"user", "i", "me", "my", "we", "our", "they", "their", "it", "its",
                "he", "she", "him", "her", "who", "which", "that"}

# POS tags to strip from the front of a noun chunk (det, possessive pron, …)
_STRIP_POS = {"DET", "PRON"}


def _clean_chunk(chunk: spacy.tokens.Span) -> tuple[str, str] | tuple[None, None]:
    """Strip leading determiners/pronouns from a noun chunk.
    Returns (canonical_text, label) or (None, None) if the chunk should be skipped."""
    tokens = [t for t in chunk if t.pos_ not in _STRIP_POS]
    if not tokens:
        return None, None
    text = " ".join(t.text for t in tokens).strip()
    if not text or text.lower() in _USER_TOKENS or len(text) < 2:
        return None, None
    label = "PROPN" if chunk.root.pos_ == "PROPN" else "CONCEPT"
    return text, label


# ── spaCy ─────────────────────────────────────────────────────────────────────

def load_spacy_model() -> spacy.Language:
    for model in ("en_core_web_lg", "en_core_web_md", "en_core_web_sm"):
        try:
            nlp = spacy.load(model)
            print(f"  Using spaCy model: {model}")
            return nlp
        except OSError:
            continue
    sys.exit(
        "No spaCy model found.\n"
        "Install one with uv, e.g.:\n"
        "  uv pip install 'en-core-web-lg @ https://github.com/explosion/"
        "spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl'"
    )


def _tok_to_ent_map(ents, sent):
    """Map token index → entity span for NER entities inside this sentence."""
    mapping = {}
    for ent in ents:
        if ent.sent == sent and ent.label_ in NER_LABELS:
            for i in range(ent.start, ent.end):
                mapping[i] = ent
    return mapping


def extract_graph(text: str, nlp: spacy.Language) -> tuple[list[dict], list[dict]]:
    """
    Return:
      entities  list of {text, label}
      relations list of {source, target, relation}

    Three extraction passes:
      1. NER  — named entities (PERSON, ORG, GPE, …)
      2. Noun chunks — concepts not covered by NER (father, car, Cajun fries, …)
      3. Adjectival complements — key descriptors (sad, happy, …)
    """
    doc = nlp(text)
    entities: list[dict] = []
    seen_ents: set[str] = set()

    # ── Pass 1: NER ────────────────────────────────────────────────────────
    ner_token_ids: set[int] = set()
    for ent in doc.ents:
        if ent.label_ in NER_LABELS:
            key = ent.text.strip().lower()
            if key not in seen_ents and key not in _USER_TOKENS:
                seen_ents.add(key)
                entities.append({"text": ent.text.strip(), "label": ent.label_})
                ner_token_ids.update(range(ent.start, ent.end))

    # ── Pass 2: noun chunks not overlapping a NER entity ──────────────────
    for chunk in doc.noun_chunks:
        if any(t.i in ner_token_ids for t in chunk):
            continue                          # already covered by NER
        clean, label = _clean_chunk(chunk)
        if clean:
            key = clean.lower()
            if key not in seen_ents:
                seen_ents.add(key)
                entities.append({"text": clean, "label": label})

    # ── Pass 3: adjectival complements (sad, happy, tired, …) ─────────────
    for token in doc:
        if token.dep_ == "acomp" and token.pos_ == "ADJ":
            key = token.text.lower()
            if key not in seen_ents:
                seen_ents.add(key)
                entities.append({"text": token.text, "label": "ATTRIBUTE"})

    # ── Relations via dependency parsing ──────────────────────────────────
    relations: list[dict] = []
    seen_rels: set[tuple] = set()

    # Build a lookup: token index → entity text (covers NER + noun chunks)
    tok_to_text: dict[int, str] = {}
    for ent in doc.ents:
        if ent.label_ in NER_LABELS:
            for i in range(ent.start, ent.end):
                tok_to_text[i] = ent.text.strip()
    for chunk in doc.noun_chunks:
        clean, _ = _clean_chunk(chunk)
        if clean and clean.lower() in seen_ents:
            for t in chunk:
                if t.i not in tok_to_text:
                    tok_to_text[t.i] = clean

    for sent in doc.sents:
        sent_entity_texts = list({tok_to_text[t.i] for t in sent if t.i in tok_to_text})

        # SVO extraction: for each VERB find its subject and object entities
        for token in sent:
            if token.pos_ not in ("VERB", "AUX"):
                continue

            subj_texts: list[str] = []
            obj_pairs: list[tuple[str, str]] = []

            for child in token.children:
                # Subject
                if child.dep_ in ("nsubj", "nsubjpass", "csubj"):
                    for t in child.subtree:
                        if t.i in tok_to_text and tok_to_text[t.i].lower() not in _USER_TOKENS:
                            subj_texts.append(tok_to_text[t.i])
                            break

                # Direct object / attribute
                elif child.dep_ in ("dobj", "attr", "oprd"):
                    for t in child.subtree:
                        if t.i in tok_to_text and tok_to_text[t.i].lower() not in _USER_TOKENS:
                            obj_pairs.append((tok_to_text[t.i], token.lemma_))
                            break

                # Prepositional object → "verb prep" as relation label
                elif child.dep_ == "prep":
                    for gc in child.children:
                        if gc.dep_ == "pobj":
                            for t in gc.subtree:
                                if t.i in tok_to_text and tok_to_text[t.i].lower() not in _USER_TOKENS:
                                    obj_pairs.append(
                                        (tok_to_text[t.i], f"{token.lemma_} {child.text}")
                                    )
                                    break

            for s_text in subj_texts:
                for o_text, rel in obj_pairs:
                    if s_text == o_text:
                        continue
                    key = (s_text.lower(), o_text.lower(), rel)
                    if key not in seen_rels:
                        seen_rels.add(key)
                        relations.append({"source": s_text, "target": o_text, "relation": rel})

        # Co-occurrence fallback: entity pairs without an explicit relation
        for i, e1 in enumerate(sent_entity_texts):
            for e2 in sent_entity_texts[i + 1:]:
                k_fwd = (e1.lower(), e2.lower())
                k_rev = (e2.lower(), e1.lower())
                already = any(
                    (r["source"].lower(), r["target"].lower()) in (k_fwd, k_rev)
                    for r in relations
                )
                if not already:
                    key = (*k_fwd, "co-occurs with")
                    if key not in seen_rels:
                        seen_rels.add(key)
                        relations.append({"source": e1, "target": e2, "relation": "co-occurs with"})

    return entities, relations


# ── mem0 API ──────────────────────────────────────────────────────────────────

def _headers(api_key: str) -> dict:
    return {"Authorization": f"Token {api_key}", "Content-Type": "application/json"}


def fetch_mem0_entities(api_key: str) -> list[dict]:
    r = requests.get(f"{API_BASE}/v1/entities/", headers=_headers(api_key), timeout=30)
    r.raise_for_status()
    data = r.json()
    return data.get("results", data) if isinstance(data, dict) else data


def fetch_mem0_memories(api_key: str, user_id: str) -> list[dict]:
    r = requests.post(
        f"{API_BASE}/v2/memories/",
        headers=_headers(api_key),
        json={"filters": {"user_id": user_id}, "page_size": 500},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    items = data.get("results", data) if isinstance(data, dict) else data
    return [
        {
            "id": m["id"],
            "text": m.get("memory", ""),
            "categories": m.get("categories", []),
        }
        for m in items
    ]


# ── Graph assembly ─────────────────────────────────────────────────────────────

def build_graph(
    mem0_entities: list[dict],
    per_entity: list[tuple[str, list[dict]]],
    nlp: spacy.Language,
) -> dict:
    nodes: dict[str, dict] = {}
    links: list[dict] = []
    seen_links: set[tuple] = set()

    def add_node(node_id: str, **kwargs) -> None:
        if node_id not in nodes:
            nodes[node_id] = {"id": node_id, "connections": 0, **kwargs}

    def add_link(src: str, tgt: str, link_type: str, label: str | None = None) -> None:
        key = (src, tgt, link_type, label or "")
        if key in seen_links:
            return
        seen_links.add(key)
        entry: dict = {"source": src, "target": tgt, "type": link_type}
        if label:
            entry["label"] = label
        links.append(entry)
        nodes[src]["connections"] += 1
        nodes[tgt]["connections"] += 1

    # ── Mem0 entity nodes ─────────────────────────────────────────────────
    for e in mem0_entities:
        eid = e.get("name") or e.get("id")
        nid = f"mem0:{eid}"
        add_node(
            nid,
            label=eid,
            group="mem0",
            entityType=e.get("type", "user"),
            totalMemories=e.get("total_memories", 0),
        )

    # ── Per-entity memories ───────────────────────────────────────────────
    for entity_id, memories in per_entity:
        mem0_nid = f"mem0:{entity_id}"

        # Canonical text map: lowercased → first-seen casing
        canonical: dict[str, str] = {}

        for mem in memories:
            text = mem.get("text", "").strip()
            if not text:
                continue

            ents, rels = extract_graph(text, nlp)

            # Register canonical names
            for ent in ents:
                key = ent["text"].lower()
                if key not in canonical:
                    canonical[key] = ent["text"]

            # spaCy entity nodes + mem0→entity links
            for ent in ents:
                canon = canonical[ent["text"].lower()]
                kg_nid = f"kg:{canon}"
                add_node(kg_nid, label=canon, group="kg", entityType=ent["label"])
                add_link(mem0_nid, kg_nid, "memory")

            # Relation links between spaCy entities
            for rel in rels:
                src_canon = canonical.get(rel["source"].lower())
                tgt_canon = canonical.get(rel["target"].lower())
                if not src_canon or not tgt_canon:
                    continue
                src_nid = f"kg:{src_canon}"
                tgt_nid = f"kg:{tgt_canon}"
                if src_nid in nodes and tgt_nid in nodes:
                    add_link(src_nid, tgt_nid, "relation", rel["relation"])

            # Category nodes
            for cat in mem.get("categories", []):
                cat_nid = f"cat:{cat}"
                add_node(cat_nid, label=cat, group="category", entityType="category")
                add_link(mem0_nid, cat_nid, "category")

    return {
        "nodes": list(nodes.values()),
        "links": links,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_fetch(args: argparse.Namespace) -> None:
    api_key = args.api_key or os.getenv("MEM0_API_KEY")
    user_filter = args.user or os.getenv("MEM0_DEFAULT_USER") or None

    if not api_key:
        sys.exit("Error: MEM0_API_KEY not set. Add it to .env or pass --api-key.")

    print("Loading spaCy model…")
    nlp = load_spacy_model()

    print("Fetching mem0 entities…")
    all_entities = fetch_mem0_entities(api_key)
    print(f"  Found {len(all_entities)} entities")

    if user_filter:
        all_entities = [
            e for e in all_entities
            if user_filter.lower() in (e.get("name") or "").lower()
        ]
        print(f"  Filtered to {len(all_entities)} matching '{user_filter}'")

    if not all_entities:
        sys.exit("No entities found. Check your API key or user filter.")

    per_entity: list[tuple[str, list[dict]]] = []
    for e in all_entities:
        eid = e.get("name") or e.get("id")
        print(f"  Fetching memories for {eid}…", end=" ", flush=True)
        try:
            mems = fetch_mem0_memories(api_key, eid)
            print(f"{len(mems)} memories")
            per_entity.append((eid, mems))
        except requests.HTTPError as exc:
            print(f"ERROR: {exc}")
            per_entity.append((eid, []))

    print("Extracting entities and relations with spaCy…")
    graph = build_graph(all_entities, per_entity, nlp)

    GRAPH_FILE.write_text(json.dumps(graph, indent=2, ensure_ascii=False))

    n_mem0 = sum(1 for n in graph["nodes"] if n["group"] == "mem0")
    n_kg   = sum(1 for n in graph["nodes"] if n["group"] == "kg")
    n_cat  = sum(1 for n in graph["nodes"] if n["group"] == "category")
    n_rel  = sum(1 for l in graph["links"] if l["type"] == "relation")

    print(f"\nDone → {GRAPH_FILE}")
    print(f"  {n_mem0} mem0 entities  |  {n_kg} knowledge nodes  |  {n_cat} categories")
    print(f"  {n_rel} extracted relations  |  {len(graph['links'])} total links")


def cmd_serve(args: argparse.Namespace) -> None:
    if not GRAPH_FILE.exists():
        sys.exit(f"No graph data at {GRAPH_FILE}. Run 'python main.py fetch' first.")

    from flask import Flask, jsonify, send_from_directory

    app = Flask(__name__, static_folder=str(Path(__file__).parent))

    @app.route("/")
    def index():
        return send_from_directory(str(Path(__file__).parent), "graph.html")

    @app.route("/api/graph")
    def graph_data():
        data = json.loads(GRAPH_FILE.read_text())
        return jsonify(data)

    port = args.port
    print(f"Graph available at http://localhost:{port}")
    print("Press Ctrl+C to stop.")
    app.run(host="0.0.0.0", port=port, debug=False)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mem0 Entity Graph Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--api-key", help="Mem0 API key (overrides MEM0_API_KEY in .env)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Fetch memories and extract entities/relations")
    p_fetch.add_argument("--user", help="Filter to a specific user_id (overrides MEM0_DEFAULT_USER)")

    p_serve = sub.add_parser("serve", help="Serve the graph at http://localhost:PORT")
    p_serve.add_argument("--port", type=int, default=8080)

    args = parser.parse_args()

    if args.command == "fetch":
        cmd_fetch(args)
    else:
        cmd_serve(args)


if __name__ == "__main__":
    main()
