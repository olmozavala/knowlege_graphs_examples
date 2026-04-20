#!/usr/bin/env python3
"""Hello-world knowledge graph builder for the micro/nanoplastics papers.

This is a compact demonstration pipeline:

1. Read the retrieved paper manifest and PDFs.
2. Extract lightweight text from each paper.
3. Use TF-IDF to propose paper-level concepts.
4. Use BioBERT embeddings to connect semantically similar papers/concepts.
5. Save a small knowledge graph as CSV, GraphML, and JSON.

The output is intentionally simple and inspectable. It is a starting point for
later work, not a substitute for a curated biomedical relation extractor.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from transformers import AutoModel, AutoTokenizer


DEFAULT_PAPERS_DIR = "/research2/osz09_data/mirco_nano_plastics_kg/papers"
DEFAULT_OUTPUT_DIR = "kg_outputs/biobert_hello_world"
DEFAULT_MODEL = "dmis-lab/biobert-base-cased-v1.2"

DOMAIN_STOPWORDS = {
    "abstract",
    "article",
    "background",
    "copyright",
    "elsevier",
    "figure",
    "full",
    "journal",
    "license",
    "methods",
    "published",
    "publisher",
    "rights",
    "springer",
    "study",
    "table",
    "university",
}

DOMAIN_ANCHORS = {
    "microplastic",
    "microplastics",
    "nanoplastic",
    "nanoplastics",
    "plastic",
    "polystyrene",
    "polyethylene",
    "polypropylene",
    "toxicity",
    "cytotoxicity",
    "genotoxicity",
    "oxidative",
    "stress",
    "inflammation",
    "inflammatory",
    "immune",
    "endocrine",
    "neurotoxicity",
    "health",
    "human",
    "lung",
    "intestinal",
    "placenta",
    "blood",
    "cardiovascular",
    "exposure",
    "inhalation",
    "ingestion",
    "dermal",
    "cells",
    "caco",
    "barrier",
    "brain",
    "cancer",
    "carcinogenic",
    "colorectal",
    "dna",
    "gut",
    "kidney",
    "liver",
    "microbiota",
    "mitochondrial",
    "oxygen",
    "reproductive",
    "ros",
}


@dataclass
class Paper:
    paper_id: str
    title: str
    doi: str
    year: str
    journal: str
    pdf_path: Path
    abstract: str
    text: str


def clean_text(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\u00ad", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def slugify(text: str, max_len: int = 80) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:max_len].strip("_") or "item"


def resolve_pdf_path(raw_path: str, papers_dir: Path) -> Path | None:
    if not raw_path:
        return None
    path = Path(raw_path)
    if path.is_absolute():
        return path if path.exists() else None

    candidates = [
        papers_dir / path,
        papers_dir.parent / path,
        Path.cwd() / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def extract_pdf_text(pdf_path: Path, max_pages: int) -> str:
    if shutil.which("pdftotext"):
        command = ["pdftotext", "-f", "1", "-l", str(max_pages), str(pdf_path), "-"]
        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=45,
            )
            if result.returncode == 0 and result.stdout.strip():
                return clean_text(result.stdout)
        except (OSError, subprocess.TimeoutExpired):
            pass

    try:
        import pypdf  # type: ignore
    except Exception:
        return ""

    try:
        reader = pypdf.PdfReader(str(pdf_path))
        pages = reader.pages[:max_pages]
        return clean_text("\n".join(page.extract_text() or "" for page in pages))
    except Exception:
        return ""


def load_manifest_rows(papers_dir: Path) -> list[dict[str, str]]:
    manifest_path = papers_dir / "retrieved_papers.csv"
    if not manifest_path.exists():
        return []
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_papers(papers_dir: Path, max_papers: int, max_pages: int) -> list[Paper]:
    rows = load_manifest_rows(papers_dir)
    papers: list[Paper] = []
    seen_paths: set[Path] = set()

    if rows:
        for row in rows:
            pdf_path = resolve_pdf_path(row.get("pdf_path", ""), papers_dir)
            if not pdf_path or pdf_path in seen_paths:
                continue
            seen_paths.add(pdf_path)
            title = clean_text(row.get("title", "")) or pdf_path.stem
            abstract = clean_text(row.get("abstract", ""))
            body = extract_pdf_text(pdf_path, max_pages=max_pages)
            combined_text = clean_text(" ".join([title, abstract, body]))
            if not combined_text:
                continue
            paper_id = f"paper:{slugify(row.get('doi') or title, 72)}"
            papers.append(
                Paper(
                    paper_id=paper_id,
                    title=title,
                    doi=clean_text(row.get("doi", "")),
                    year=clean_text(row.get("year", "")),
                    journal=clean_text(row.get("journal", "")),
                    pdf_path=pdf_path,
                    abstract=abstract,
                    text=combined_text,
                )
            )
            if len(papers) >= max_papers:
                return papers

    for pdf_path in sorted(papers_dir.glob("*.pdf")):
        if pdf_path in seen_paths:
            continue
        body = extract_pdf_text(pdf_path, max_pages=max_pages)
        title = pdf_path.stem.replace("_", " ").replace("-", " ")
        combined_text = clean_text(" ".join([title, body]))
        if not combined_text:
            continue
        papers.append(
            Paper(
                paper_id=f"paper:{slugify(pdf_path.stem, 72)}",
                title=title,
                doi="",
                year="",
                journal="",
                pdf_path=pdf_path,
                abstract="",
                text=combined_text,
            )
        )
        if len(papers) >= max_papers:
            break
    return papers


def useful_term(term: str) -> bool:
    words = term.lower().split()
    if not words:
        return False
    if any(word in DOMAIN_STOPWORDS for word in words):
        return False
    if len(term) < 5 or re.search(r"\d{4,}", term):
        return False
    return any(anchor in term.lower() for anchor in DOMAIN_ANCHORS)


def extract_concepts(
    papers: list[Paper],
    concepts_per_paper: int,
    max_features: int = 800,
) -> dict[str, list[tuple[str, float]]]:
    stop_words = sorted(set(ENGLISH_STOP_WORDS).union(DOMAIN_STOPWORDS))
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=stop_words,
        ngram_range=(1, 3),
        min_df=1,
        max_df=0.85,
        max_features=max_features,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9/\-]{2,}\b",
    )
    matrix = vectorizer.fit_transform([paper.text for paper in papers])
    features = np.array(vectorizer.get_feature_names_out())
    concepts_by_paper: dict[str, list[tuple[str, float]]] = {}

    for row_idx, paper in enumerate(papers):
        row = matrix.getrow(row_idx)
        if row.nnz == 0:
            concepts_by_paper[paper.paper_id] = []
            continue
        pairs = sorted(
            zip(row.indices, row.data),
            key=lambda item: item[1],
            reverse=True,
        )
        concepts: list[tuple[str, float]] = []
        seen: set[str] = set()
        for feature_idx, score in pairs:
            term = features[feature_idx].strip().lower()
            term = re.sub(r"\s+", " ", term)
            if term in seen or not useful_term(term):
                continue
            seen.add(term)
            concepts.append((term, float(score)))
            if len(concepts) >= concepts_per_paper:
                break
        concepts_by_paper[paper.paper_id] = concepts
    return concepts_by_paper


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def embed_texts(
    texts: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    batch_size: int,
    max_length: int,
    device: str,
) -> np.ndarray:
    vectors: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            output = model(**encoded)
            pooled = mean_pool(output.last_hidden_state, encoded["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.cpu().numpy())
    return np.vstack(vectors) if vectors else np.empty((0, 0))


def load_biobert(model_name: str, device: str) -> tuple[AutoTokenizer, AutoModel]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return tokenizer, model


def cosine_pairs(vectors: np.ndarray, threshold: float, top_k: int) -> list[tuple[int, int, float]]:
    if len(vectors) < 2:
        return []
    similarity = vectors @ vectors.T
    pairs: list[tuple[int, int, float]] = []
    for i in range(similarity.shape[0]):
        candidates = [
            (j, float(similarity[i, j]))
            for j in range(similarity.shape[1])
            if j != i and similarity[i, j] >= threshold
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)
        for j, score in candidates[:top_k]:
            if i < j:
                pairs.append((i, j, score))
    return pairs


def build_graph(
    papers: list[Paper],
    concepts_by_paper: dict[str, list[tuple[str, float]]],
    paper_vectors: np.ndarray,
    concept_vectors: np.ndarray,
    concept_labels: list[str],
    paper_similarity_threshold: float,
    concept_similarity_threshold: float,
    top_k_similar: int,
) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()

    for paper in papers:
        graph.add_node(
            paper.paper_id,
            label=paper.title,
            node_type="Paper",
            doi=paper.doi,
            year=paper.year,
            journal=paper.journal,
            pdf_path=str(paper.pdf_path),
        )

    for concept in concept_labels:
        graph.add_node(
            f"concept:{slugify(concept, 90)}",
            label=concept,
            node_type="Concept",
        )

    concept_counts: dict[tuple[str, str], int] = {}
    for paper in papers:
        concept_nodes = []
        for concept, tfidf_score in concepts_by_paper.get(paper.paper_id, []):
            concept_node = f"concept:{slugify(concept, 90)}"
            concept_nodes.append(concept_node)
            graph.add_edge(
                paper.paper_id,
                concept_node,
                relation="MENTIONS",
                weight=round(tfidf_score, 6),
                evidence="tfidf_from_paper_text",
            )
        for idx, left in enumerate(concept_nodes):
            for right in concept_nodes[idx + 1 :]:
                key = tuple(sorted([left, right]))
                concept_counts[key] = concept_counts.get(key, 0) + 1

    for (left, right), count in concept_counts.items():
        if count > 1:
            graph.add_edge(
                left,
                right,
                relation="CO_OCCURS_IN_PAPERS",
                weight=count,
                evidence="shared_paper_mentions",
            )

    for left_idx, right_idx, score in cosine_pairs(
        paper_vectors,
        threshold=paper_similarity_threshold,
        top_k=top_k_similar,
    ):
        graph.add_edge(
            papers[left_idx].paper_id,
            papers[right_idx].paper_id,
            relation="BIOBERT_SIMILAR_TO",
            weight=round(score, 6),
            evidence="biobert_mean_pooled_embedding",
        )

    for left_idx, right_idx, score in cosine_pairs(
        concept_vectors,
        threshold=concept_similarity_threshold,
        top_k=top_k_similar,
    ):
        left = f"concept:{slugify(concept_labels[left_idx], 90)}"
        right = f"concept:{slugify(concept_labels[right_idx], 90)}"
        graph.add_edge(
            left,
            right,
            relation="BIOBERT_SIMILAR_TO",
            weight=round(score, 6),
            evidence="biobert_mean_pooled_embedding",
        )

    return graph


def write_outputs(graph: nx.MultiDiGraph, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    nodes_path = output_dir / "nodes.csv"
    edges_path = output_dir / "edges.csv"
    graphml_path = output_dir / "kg.graphml"
    json_path = output_dir / "kg.json"
    summary_path = output_dir / "summary.json"

    with nodes_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["id", "label", "node_type", "doi", "year", "journal", "pdf_path"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for node_id, attrs in graph.nodes(data=True):
            writer.writerow({"id": node_id, **{key: attrs.get(key, "") for key in fieldnames if key != "id"}})

    with edges_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["source", "target", "relation", "weight", "evidence"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for source, target, attrs in graph.edges(data=True):
            writer.writerow(
                {
                    "source": source,
                    "target": target,
                    "relation": attrs.get("relation", ""),
                    "weight": attrs.get("weight", ""),
                    "evidence": attrs.get("evidence", ""),
                }
            )

    nx.write_graphml(graph, graphml_path)

    try:
        graph_json = nx.node_link_data(graph, edges="edges")
    except TypeError:
        graph_json = nx.node_link_data(graph, link="edges")
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(graph_json, handle, indent=2)

    summary = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "node_types": count_node_types(graph),
        "edge_relations": count_edge_relations(graph),
        "outputs": {
            "nodes_csv": str(nodes_path),
            "edges_csv": str(edges_path),
            "graphml": str(graphml_path),
            "json": str(json_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def count_node_types(graph: nx.MultiDiGraph) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _, attrs in graph.nodes(data=True):
        node_type = attrs.get("node_type", "Unknown")
        counts[node_type] = counts.get(node_type, 0) + 1
    return counts


def count_edge_relations(graph: nx.MultiDiGraph) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _, _, attrs in graph.edges(data=True):
        relation = attrs.get("relation", "UNKNOWN")
        counts[relation] = counts.get(relation, 0) + 1
    return counts


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers-dir", default=DEFAULT_PAPERS_DIR, help="Folder with PDFs and retrieved_papers.csv.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Folder where KG outputs are written.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="BioBERT Hugging Face model name or local path.")
    parser.add_argument("--max-papers", type=int, default=8, help="Maximum PDFs to process for this hello-world example.")
    parser.add_argument("--max-pages", type=int, default=2, help="PDF pages to extract per paper.")
    parser.add_argument("--concepts-per-paper", type=int, default=10, help="TF-IDF concepts to attach per paper.")
    parser.add_argument("--batch-size", type=int, default=8, help="BioBERT embedding batch size.")
    parser.add_argument("--max-length", type=int, default=256, help="Maximum BioBERT token length.")
    parser.add_argument("--paper-similarity-threshold", type=float, default=0.88, help="Cosine threshold for paper-paper edges.")
    parser.add_argument("--concept-similarity-threshold", type=float, default=0.91, help="Cosine threshold for concept-concept BioBERT edges.")
    parser.add_argument("--top-k-similar", type=int, default=3, help="Maximum semantic-similarity edges per node.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Torch device.")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    papers_dir = Path(args.papers_dir)
    output_dir = Path(args.output_dir)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    print(f"Papers directory: {papers_dir}")
    print(f"Output directory: {output_dir}")
    print(f"BioBERT model: {args.model}")
    print(f"Device: {device}")

    papers = load_papers(papers_dir, max_papers=args.max_papers, max_pages=args.max_pages)
    if not papers:
        print("No papers found. Run scripts/fetch_relevant_papers.py first.", file=sys.stderr)
        return 1
    print(f"Loaded papers: {len(papers)}")

    concepts_by_paper = extract_concepts(
        papers,
        concepts_per_paper=args.concepts_per_paper,
    )
    concept_labels = sorted(
        {
            concept
            for concepts in concepts_by_paper.values()
            for concept, _ in concepts
        }
    )
    print(f"Extracted concepts: {len(concept_labels)}")

    paper_texts = [
        clean_text(" ".join([paper.title, paper.abstract, paper.text[:1500]]))
        for paper in papers
    ]
    print("Loading BioBERT...")
    tokenizer, model = load_biobert(args.model, device=device)

    print("Embedding papers with BioBERT...")
    paper_vectors = embed_texts(
        paper_texts,
        tokenizer=tokenizer,
        model=model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
    )

    print("Embedding concepts with BioBERT...")
    concept_vectors = embed_texts(
        concept_labels,
        tokenizer=tokenizer,
        model=model,
        batch_size=args.batch_size,
        max_length=64,
        device=device,
    )

    graph = build_graph(
        papers=papers,
        concepts_by_paper=concepts_by_paper,
        paper_vectors=paper_vectors,
        concept_vectors=concept_vectors,
        concept_labels=concept_labels,
        paper_similarity_threshold=args.paper_similarity_threshold,
        concept_similarity_threshold=args.concept_similarity_threshold,
        top_k_similar=args.top_k_similar,
    )
    write_outputs(graph, output_dir)

    print(f"Graph nodes: {graph.number_of_nodes()}")
    print(f"Graph edges: {graph.number_of_edges()}")
    print(f"Node types: {count_node_types(graph)}")
    print(f"Edge relations: {count_edge_relations(graph)}")
    print(f"Wrote outputs to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
