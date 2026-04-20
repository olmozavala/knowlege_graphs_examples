#!/usr/bin/env python3
"""Find and download open-access papers relevant to a research topic.

The script uses existing PDFs as seed context, searches public scholarly
indexes, ranks candidate papers by topic relevance, and downloads only openly
available PDFs into the configured papers directory.

Sources:
  - OpenAlex Works API
  - Europe PMC REST API

It does not bypass paywalls. Papers without an open PDF URL are kept in the
metadata manifest for later review.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable


DEFAULT_TOPIC = "effects of microplastics and nanoplastics on human health"
DEFAULT_SEED_DIR = "papers"
DEFAULT_PAPERS_DIR = "/research2/osz09_data/mirco_nano_plastics_kg/papers"
DEFAULT_YEARS_BACK = 5
DEFAULT_MAX_RESULTS = 120
DEFAULT_DOWNLOAD_LIMIT = 40
DEFAULT_MIN_SCORE = 8.0

OPENALEX_API = "https://api.openalex.org/works"
EUROPE_PMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

PLASTIC_TERMS = (
    "microplastic",
    "microplastics",
    "nanoplastic",
    "nanoplastics",
    "micro/nanoplastic",
    "micro-nanoplastic",
    "plastic particle",
    "plastic particles",
    "polystyrene microplastic",
    "polystyrene nanoparticle",
)

HEALTH_TERMS = (
    "human",
    "health",
    "toxicity",
    "toxicological",
    "cytotoxicity",
    "genotoxicity",
    "oxidative stress",
    "inflammation",
    "inflammatory",
    "immune",
    "immunotoxicity",
    "endocrine",
    "neurotoxicity",
    "cardiovascular",
    "respiratory",
    "pulmonary",
    "lung",
    "intestinal",
    "gut",
    "placenta",
    "placental",
    "blood",
    "endothelial",
    "cell",
    "cells",
    "tissue",
    "exposure",
    "ingestion",
    "inhalation",
    "epidemiology",
    "risk assessment",
    "carcinogenic",
    "reproductive",
)

ENVIRONMENT_ONLY_TERMS = (
    "aquatic",
    "marine",
    "soil",
    "crop",
    "crops",
    "plant",
    "plants",
    "veterinary",
    "fish",
    "zebrafish",
    "mussel",
    "bivalve",
)

SEED_PHRASE_LIBRARY = (
    "oxidative stress",
    "inflammation",
    "cytotoxicity",
    "genotoxicity",
    "immune response",
    "epithelial cells",
    "lung cells",
    "intestinal barrier",
    "gut microbiota",
    "blood brain barrier",
    "cardiovascular",
    "placenta",
    "placental",
    "polystyrene",
    "polyethylene",
    "polypropylene",
    "polyvinyl chloride",
    "phthalates",
    "bisphenol",
    "endocrine disruption",
    "exposure assessment",
    "risk assessment",
)

STOPWORDS = {
    "about",
    "after",
    "also",
    "among",
    "and",
    "are",
    "because",
    "been",
    "between",
    "both",
    "from",
    "have",
    "into",
    "more",
    "most",
    "such",
    "that",
    "their",
    "these",
    "this",
    "through",
    "using",
    "were",
    "with",
    "within",
}


@dataclass
class Candidate:
    title: str
    doi: str = ""
    year: str = ""
    authors: list[str] = field(default_factory=list)
    journal: str = ""
    abstract: str = ""
    keywords: list[str] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)
    source_ids: dict[str, str] = field(default_factory=dict)
    landing_url: str = ""
    pdf_urls: list[str] = field(default_factory=list)
    cited_by_count: int = 0
    score: float = 0.0
    score_notes: list[str] = field(default_factory=list)
    download_status: str = "not_attempted"
    pdf_path: str = ""


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def normalize_doi(doi: str) -> str:
    doi = (doi or "").strip().lower()
    doi = doi.removeprefix("https://doi.org/")
    doi = doi.removeprefix("http://doi.org/")
    return doi.rstrip(".")


def slugify(text: str, max_len: int = 90) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return text[:max_len].strip("-") or "paper"


def candidate_key(candidate: Candidate) -> str:
    if candidate.doi:
        return f"doi:{normalize_doi(candidate.doi)}"
    return f"title:{slugify(candidate.title, 120)}"


def unique_items(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        item = normalize_space(item)
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def http_json(url: str, user_agent: str, delay: float, retries: int = 3) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        if attempt > 1:
            time.sleep(delay * attempt)
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": user_agent,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
    raise RuntimeError(f"Could not fetch JSON after {retries} attempts: {url}") from last_error


def abstract_from_openalex(index: dict[str, list[int]] | None) -> str:
    if not index:
        return ""
    words: list[tuple[int, str]] = []
    for word, positions in index.items():
        for position in positions:
            words.append((position, word))
    words.sort()
    return " ".join(word for _, word in words)


def author_names_from_openalex(work: dict[str, Any], limit: int = 12) -> list[str]:
    authors = []
    for authorship in work.get("authorships", [])[:limit]:
        author = authorship.get("author") or {}
        display_name = author.get("display_name")
        if display_name:
            authors.append(display_name)
    return authors


def pdf_urls_from_openalex(work: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    locations = [
        work.get("best_oa_location") or {},
        work.get("primary_location") or {},
        *(work.get("locations") or []),
    ]
    for location in locations:
        pdf_url = location.get("pdf_url")
        if pdf_url:
            urls.append(pdf_url)
        oa_url = (work.get("open_access") or {}).get("oa_url")
        if oa_url and oa_url.lower().endswith(".pdf"):
            urls.append(oa_url)
    return unique_items(urls)


def candidate_from_openalex(work: dict[str, Any]) -> Candidate:
    primary = work.get("primary_location") or {}
    source = primary.get("source") or {}
    candidate = Candidate(
        title=normalize_space(work.get("title") or work.get("display_name") or ""),
        doi=normalize_doi(work.get("doi") or ""),
        year=str(work.get("publication_year") or ""),
        authors=author_names_from_openalex(work),
        journal=normalize_space(source.get("display_name") or ""),
        abstract=normalize_space(abstract_from_openalex(work.get("abstract_inverted_index"))),
        keywords=[
            item.get("display_name", "")
            for item in (work.get("keywords") or [])
            if item.get("display_name")
        ],
        sources={"OpenAlex"},
        source_ids={"OpenAlex": work.get("id", "")},
        landing_url=work.get("id", ""),
        pdf_urls=pdf_urls_from_openalex(work),
        cited_by_count=int(work.get("cited_by_count") or 0),
    )
    return candidate


def search_openalex(
    query: str,
    max_results: int,
    from_year: int | None,
    user_agent: str,
    delay: float,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    cursor = "*"
    per_page = min(100, max(10, max_results))
    filters = ["type:article", "is_oa:true"]
    if from_year:
        filters.append(f"from_publication_date:{from_year}-01-01")

    while len(candidates) < max_results:
        params = {
            "search": query,
            "filter": ",".join(filters),
            "per-page": str(min(per_page, max_results - len(candidates))),
            "cursor": cursor,
        }
        url = f"{OPENALEX_API}?{urllib.parse.urlencode(params)}"
        data = http_json(url, user_agent=user_agent, delay=delay)
        for work in data.get("results", []):
            title = normalize_space(work.get("title") or work.get("display_name") or "")
            if title:
                candidates.append(candidate_from_openalex(work))
        next_cursor = (data.get("meta") or {}).get("next_cursor")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        time.sleep(delay)
    return candidates


def pdf_urls_from_europe_pmc(item: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    full_text_urls = (item.get("fullTextUrlList") or {}).get("fullTextUrl", [])
    for entry in full_text_urls:
        if entry.get("availabilityCode") != "OA":
            continue
        if (entry.get("documentStyle") or "").lower() == "pdf":
            urls.append(entry.get("url", ""))
    return unique_items(urls)


def candidate_from_europe_pmc(item: dict[str, Any]) -> Candidate:
    journal_info = item.get("journalInfo") or {}
    journal = journal_info.get("journal", {}).get("title") or journal_info.get("journalTitle") or ""
    author_string = normalize_space(item.get("authorString") or "")
    authors = [author.strip() for author in author_string.rstrip(".").split(",") if author.strip()]
    keywords = []
    keyword_list = (item.get("keywordList") or {}).get("keyword", [])
    if isinstance(keyword_list, list):
        keywords = [str(keyword) for keyword in keyword_list]
    candidate = Candidate(
        title=normalize_space(item.get("title") or ""),
        doi=normalize_doi(item.get("doi") or ""),
        year=str(item.get("pubYear") or ""),
        authors=authors[:12],
        journal=normalize_space(journal),
        abstract=normalize_space(item.get("abstractText") or ""),
        keywords=keywords,
        sources={"EuropePMC"},
        source_ids={"EuropePMC": f"{item.get('source', '')}:{item.get('id', '')}"},
        landing_url=f"https://europepmc.org/article/{item.get('source', '')}/{item.get('id', '')}",
        pdf_urls=pdf_urls_from_europe_pmc(item),
        cited_by_count=int(item.get("citedByCount") or 0),
    )
    return candidate


def europe_pmc_query(topic: str, seed_terms: list[str]) -> str:
    plastic_clause = '(microplastic* OR nanoplastic* OR "micro/nanoplastic*" OR "plastic particles")'
    health_clause = (
        '("human health" OR human* OR toxicity OR cytotoxicity OR genotoxicity '
        'OR inflammation OR "oxidative stress" OR exposure OR inhalation OR ingestion '
        'OR lung OR intestinal OR placenta OR cardiovascular OR immune)'
    )
    return f"{plastic_clause} AND {health_clause} AND OPEN_ACCESS:y"


def search_europe_pmc(
    topic: str,
    seed_terms: list[str],
    max_results: int,
    from_year: int | None,
    user_agent: str,
    delay: float,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    cursor = "*"
    page_size = min(100, max(10, max_results))
    query = europe_pmc_query(topic, seed_terms)
    if from_year:
        query = f"{query} AND FIRST_PDATE:[{from_year}-01-01 TO 3000-12-31]"

    while len(candidates) < max_results:
        params = {
            "query": query,
            "format": "json",
            "resultType": "core",
            "pageSize": str(min(page_size, max_results - len(candidates))),
            "cursorMark": cursor,
        }
        url = f"{EUROPE_PMC_API}?{urllib.parse.urlencode(params)}"
        data = http_json(url, user_agent=user_agent, delay=delay)
        results = (data.get("resultList") or {}).get("result", [])
        for item in results:
            title = normalize_space(item.get("title") or "")
            if title:
                candidates.append(candidate_from_europe_pmc(item))
        next_cursor = data.get("nextCursorMark")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        time.sleep(delay)
    return candidates


def pdf_text_with_pdftotext(pdf_path: Path, max_pages: int) -> str:
    if not shutil.which("pdftotext"):
        return ""
    command = ["pdftotext", "-f", "1", "-l", str(max_pages), str(pdf_path), "-"]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=25,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if result.returncode != 0:
        return ""
    return result.stdout


def pdf_text_with_pypdf(pdf_path: Path, max_pages: int) -> str:
    try:
        import pypdf  # type: ignore
    except Exception:
        return ""
    try:
        reader = pypdf.PdfReader(str(pdf_path))
        pages = reader.pages[:max_pages]
        return "\n".join(page.extract_text() or "" for page in pages)
    except Exception:
        return ""


def seed_text_from_pdfs(papers_dir: Path, max_pages: int) -> str:
    chunks: list[str] = []
    for pdf_path in sorted(papers_dir.glob("*.pdf")):
        text = pdf_text_with_pdftotext(pdf_path, max_pages=max_pages)
        if not text:
            text = pdf_text_with_pypdf(pdf_path, max_pages=max_pages)
        chunks.append(pdf_path.stem.replace("-", " ").replace("_", " "))
        if text:
            chunks.append(text[:12000])
    return "\n".join(chunks)


def seed_text_from_pdf_dirs(seed_dirs: Iterable[Path], max_pages: int) -> tuple[str, int]:
    seen: set[Path] = set()
    for seed_dir in seed_dirs:
        if not seed_dir.exists():
            continue
        for pdf_path in sorted(seed_dir.glob("*.pdf")):
            resolved = pdf_path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
    if not seen:
        return "", 0

    chunks: list[str] = []
    for pdf_path in sorted(seen, key=str):
        text = pdf_text_with_pdftotext(pdf_path, max_pages=max_pages)
        if not text:
            text = pdf_text_with_pypdf(pdf_path, max_pages=max_pages)
        chunks.append(pdf_path.stem.replace("-", " ").replace("_", " "))
        if text:
            chunks.append(text[:12000])
    return "\n".join(chunks), len(seen)


def extract_seed_terms(seed_text: str, limit: int = 14) -> list[str]:
    lower = seed_text.lower()
    phrases = [phrase for phrase in SEED_PHRASE_LIBRARY if phrase in lower]
    tokens = [
        token
        for token in re.findall(r"[a-z][a-z-]{4,}", lower)
        if token not in STOPWORDS
        and not token.startswith("microplastic")
        and not token.startswith("nanoplastic")
    ]
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    top_tokens = [token for token, _ in sorted(counts.items(), key=lambda item: item[1], reverse=True)[:10]]
    return unique_items([*phrases, *top_tokens])[:limit]


def extract_seed_dois(seed_text: str) -> list[str]:
    matches = re.findall(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", seed_text, flags=re.IGNORECASE)
    return unique_items(normalize_doi(match) for match in matches)


def build_openalex_queries(topic: str, seed_terms: list[str]) -> list[str]:
    base_queries = [
        topic,
        "microplastics nanoplastics human health toxicity exposure",
        "microplastics human health inflammation oxidative stress",
        "nanoplastics human cells cytotoxicity genotoxicity",
        "microplastics nanoplastics inhalation ingestion human exposure",
    ]
    seed_queries = [f"microplastics nanoplastics human {term}" for term in seed_terms[:8]]
    return unique_items([*base_queries, *seed_queries])


def text_for_scoring(candidate: Candidate) -> tuple[str, str, str]:
    title = candidate.title.lower()
    abstract = candidate.abstract.lower()
    keywords = " ".join(candidate.keywords).lower()
    return title, abstract, keywords


def score_candidate(candidate: Candidate, seed_terms: list[str], topic: str) -> tuple[float, list[str]]:
    title, abstract, keywords = text_for_scoring(candidate)
    combined = f"{title} {abstract} {keywords}"
    notes: list[str] = []

    has_plastic = any(term in combined for term in PLASTIC_TERMS)
    has_health = any(term in combined for term in HEALTH_TERMS)
    if not has_plastic or not has_health:
        return 0.0, ["missing plastic term or human-health context"]

    score = 0.0
    for term in PLASTIC_TERMS:
        if term in title:
            score += 4
        elif term in abstract or term in keywords:
            score += 2
    for term in HEALTH_TERMS:
        if term in title:
            score += 3
        elif term in abstract or term in keywords:
            score += 1
    for term in seed_terms:
        term_l = term.lower()
        if term_l in title:
            score += 2
            notes.append(f"seed-title:{term}")
        elif term_l in abstract or term_l in keywords:
            score += 1
            notes.append(f"seed:{term}")

    topic_terms = [token for token in re.findall(r"[a-z]+", topic.lower()) if token not in STOPWORDS]
    topic_hits = sum(1 for token in topic_terms if token in combined)
    score += min(topic_hits, 8)

    if "human" in title:
        score += 4
    elif "human" in combined:
        score += 2
    if "review" in title:
        score += 1
    if candidate.pdf_urls:
        score += 1
    if candidate.cited_by_count:
        score += min(candidate.cited_by_count / 50.0, 4.0)

    environment_only_hits = sum(1 for term in ENVIRONMENT_ONLY_TERMS if term in title)
    if environment_only_hits and "human" not in combined:
        score -= environment_only_hits * 2
        notes.append("penalty:environment-only title")

    notes.insert(0, f"plastic={has_plastic}")
    notes.insert(1, f"health={has_health}")
    return round(score, 3), notes[:12]


def merge_candidate(existing: Candidate, incoming: Candidate) -> Candidate:
    existing.sources.update(incoming.sources)
    existing.source_ids.update({k: v for k, v in incoming.source_ids.items() if v})
    if not existing.doi and incoming.doi:
        existing.doi = incoming.doi
    if not existing.year and incoming.year:
        existing.year = incoming.year
    if not existing.authors and incoming.authors:
        existing.authors = incoming.authors
    if not existing.journal and incoming.journal:
        existing.journal = incoming.journal
    if len(incoming.abstract) > len(existing.abstract):
        existing.abstract = incoming.abstract
    existing.keywords = unique_items([*existing.keywords, *incoming.keywords])
    existing.pdf_urls = unique_items([*existing.pdf_urls, *incoming.pdf_urls])
    if not existing.landing_url and incoming.landing_url:
        existing.landing_url = incoming.landing_url
    existing.cited_by_count = max(existing.cited_by_count, incoming.cited_by_count)
    return existing


def dedupe_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    merged: dict[str, Candidate] = {}
    for candidate in candidates:
        key = candidate_key(candidate)
        if key in merged:
            merge_candidate(merged[key], candidate)
        else:
            merged[key] = candidate
    return list(merged.values())


def safe_pdf_name(candidate: Candidate) -> str:
    year = candidate.year or "unknown-year"
    first_author = slugify(candidate.authors[0].split()[-1], 24) if candidate.authors else "unknown-author"
    title = slugify(candidate.title, 72)
    digest_source = candidate.doi or candidate.title
    digest = hashlib.sha1(digest_source.encode("utf-8")).hexdigest()[:8]
    return f"{year}_{first_author}_{title}_{digest}.pdf"


def download_pdf(url: str, target_path: Path, user_agent: str, max_mb: int = 80) -> tuple[bool, str]:
    url = sanitize_url(url)
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/pdf,*/*",
            "User-Agent": user_agent,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > max_mb * 1024 * 1024:
                return False, f"too_large>{max_mb}MB"

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf.part") as tmp:
                tmp_path = Path(tmp.name)
                total = 0
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_mb * 1024 * 1024:
                        tmp.close()
                        tmp_path.unlink(missing_ok=True)
                        return False, f"too_large>{max_mb}MB"
                    tmp.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.InvalidURL) as exc:
        return False, f"download_error:{type(exc).__name__}"

    try:
        with tmp_path.open("rb") as handle:
            first_bytes = handle.read(2048).lstrip()
        if not first_bytes.startswith(b"%PDF"):
            tmp_path.unlink(missing_ok=True)
            return False, "not_a_pdf"
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_path), str(target_path))
    finally:
        tmp_path.unlink(missing_ok=True)
    return True, "downloaded"


def sanitize_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url.strip())
    if not parts.scheme or not parts.netloc:
        return url
    path = urllib.parse.quote(parts.path, safe="/%:@")
    query = urllib.parse.quote(parts.query, safe="=&%/:;+,-._~")
    fragment = urllib.parse.quote(parts.fragment, safe="=&%/:;+,-._~")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, query, fragment))


def candidate_to_record(candidate: Candidate, papers_dir: Path) -> dict[str, Any]:
    pdf_path = candidate.pdf_path
    if pdf_path:
        try:
            pdf_path = str(Path(pdf_path).relative_to(papers_dir.parent))
        except ValueError:
            pass
    return {
        "score": candidate.score,
        "title": candidate.title,
        "doi": candidate.doi,
        "year": candidate.year,
        "authors": "; ".join(candidate.authors),
        "journal": candidate.journal,
        "sources": "; ".join(sorted(candidate.sources)),
        "source_ids": json.dumps(candidate.source_ids, sort_keys=True),
        "landing_url": candidate.landing_url,
        "pdf_urls": "; ".join(candidate.pdf_urls),
        "cited_by_count": candidate.cited_by_count,
        "keywords": "; ".join(candidate.keywords),
        "score_notes": "; ".join(candidate.score_notes),
        "download_status": candidate.download_status,
        "pdf_path": pdf_path,
        "abstract": candidate.abstract,
    }


def write_manifests(candidates: list[Candidate], papers_dir: Path) -> None:
    papers_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = papers_dir / "retrieved_papers.jsonl"
    csv_path = papers_dir / "retrieved_papers.csv"
    records = [candidate_to_record(candidate, papers_dir) for candidate in candidates]

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    fieldnames = list(records[0].keys()) if records else [
        "score",
        "title",
        "doi",
        "year",
        "authors",
        "journal",
        "sources",
        "source_ids",
        "landing_url",
        "pdf_urls",
        "cited_by_count",
        "keywords",
        "score_notes",
        "download_status",
        "pdf_path",
        "abstract",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default=DEFAULT_TOPIC, help="Research topic to search for.")
    parser.add_argument("--papers-dir", default=DEFAULT_PAPERS_DIR, help="Directory where downloaded PDFs and manifests are saved.")
    parser.add_argument("--seed-dir", default=DEFAULT_SEED_DIR, help="Directory containing existing seed PDFs.")
    parser.add_argument(
        "--years-back",
        type=int,
        default=DEFAULT_YEARS_BACK,
        help="Publication-year window to search, including the current year. Use 0 to disable.",
    )
    parser.add_argument("--max-results", type=int, default=DEFAULT_MAX_RESULTS, help="Maximum ranked candidates to keep.")
    parser.add_argument("--download-limit", type=int, default=DEFAULT_DOWNLOAD_LIMIT, help="Maximum PDFs to download.")
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE, help="Minimum relevance score to keep.")
    parser.add_argument("--from-year", type=int, default=None, help="Only include papers from this year or later. Overrides --years-back.")
    parser.add_argument("--seed-pages", type=int, default=3, help="Pages to inspect from each seed PDF.")
    parser.add_argument("--delay", type=float, default=0.4, help="Delay between API/download requests in seconds.")
    parser.add_argument("--email", default=os.environ.get("OPENALEX_MAILTO", ""), help="Optional email for polite API use.")
    parser.add_argument("--dry-run", action="store_true", help="Search and write manifests, but do not download PDFs.")
    parser.add_argument("--no-download", action="store_true", help="Skip PDF downloads.")
    return parser.parse_args(argv)


def effective_from_year(from_year: int | None, years_back: int, current_year: int | None = None) -> int | None:
    if from_year is not None:
        return from_year
    if years_back <= 0:
        return None
    year = current_year or date.today().year
    return year - years_back + 1


def user_agent(email: str) -> str:
    suffix = f" (mailto:{email})" if email else ""
    return f"knowledge-graphs-paper-fetcher/0.1{suffix}"


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    papers_dir = Path(args.papers_dir)
    seed_dir = Path(args.seed_dir)
    papers_dir.mkdir(parents=True, exist_ok=True)
    agent = user_agent(args.email)
    from_year = effective_from_year(args.from_year, args.years_back)

    print(f"Topic: {args.topic}")
    print(f"Papers directory: {papers_dir}")
    print(f"Seed directory: {seed_dir}")
    print(f"Publication year filter: {from_year or 'all years'}")
    print("Reading seed PDFs...")
    seed_text, seed_pdf_count = seed_text_from_pdf_dirs(
        [seed_dir, papers_dir],
        max_pages=args.seed_pages,
    )
    seed_terms = extract_seed_terms(seed_text)
    seed_dois = extract_seed_dois(seed_text)
    print(f"Seed PDFs: {seed_pdf_count}")
    print(f"Seed terms: {', '.join(seed_terms) if seed_terms else '(none)'}")
    if seed_dois:
        print(f"Seed DOIs found: {len(seed_dois)}")

    openalex_queries = build_openalex_queries(args.topic, seed_terms)
    per_query_limit = max(10, min(60, args.max_results // max(1, len(openalex_queries)) + 5))
    all_candidates: list[Candidate] = []

    print("Searching OpenAlex...")
    for query in openalex_queries:
        try:
            results = search_openalex(
                query=query,
                max_results=per_query_limit,
                from_year=from_year,
                user_agent=agent,
                delay=args.delay,
            )
        except RuntimeError as exc:
            print(f"  OpenAlex query failed: {query!r}: {exc}", file=sys.stderr)
            continue
        all_candidates.extend(results)
        print(f"  {len(results):3d} candidates for {query!r}")
        time.sleep(args.delay)

    print("Searching Europe PMC...")
    try:
        epmc_results = search_europe_pmc(
            topic=args.topic,
            seed_terms=seed_terms,
            max_results=args.max_results,
            from_year=from_year,
            user_agent=agent,
            delay=args.delay,
        )
        all_candidates.extend(epmc_results)
        print(f"  {len(epmc_results):3d} candidates")
    except RuntimeError as exc:
        print(f"  Europe PMC query failed: {exc}", file=sys.stderr)

    print("Ranking and deduplicating...")
    candidates = dedupe_candidates(all_candidates)
    for candidate in candidates:
        candidate.score, candidate.score_notes = score_candidate(candidate, seed_terms, args.topic)

    ranked = [
        candidate
        for candidate in sorted(candidates, key=lambda item: item.score, reverse=True)
        if candidate.score >= args.min_score
    ][: args.max_results]

    print(f"Kept {len(ranked)} relevant candidates from {len(candidates)} unique candidates.")

    should_download = not args.dry_run and not args.no_download
    downloads_attempted = 0
    downloads_succeeded = 0
    pdfs_available = 0
    if should_download:
        print("Downloading open-access PDFs...")
        for candidate in ranked:
            if pdfs_available >= args.download_limit:
                candidate.download_status = "download_limit_reached"
                continue
            if not candidate.pdf_urls:
                candidate.download_status = "no_pdf_url"
                continue
            pdf_name = safe_pdf_name(candidate)
            target_path = papers_dir / pdf_name
            if target_path.exists():
                candidate.download_status = "already_exists"
                candidate.pdf_path = str(target_path)
                pdfs_available += 1
                continue

            for url in candidate.pdf_urls:
                downloads_attempted += 1
                ok, status = download_pdf(url, target_path, user_agent=agent)
                candidate.download_status = status
                if ok:
                    candidate.pdf_path = str(target_path)
                    downloads_succeeded += 1
                    pdfs_available += 1
                    break
                time.sleep(args.delay)
            if not candidate.pdf_path and candidate.download_status == "not_attempted":
                candidate.download_status = "download_failed"
            time.sleep(args.delay)
    else:
        for candidate in ranked:
            candidate.download_status = "dry_run" if args.dry_run else "download_skipped"

    write_manifests(ranked, papers_dir)
    print(f"Wrote {papers_dir / 'retrieved_papers.jsonl'}")
    print(f"Wrote {papers_dir / 'retrieved_papers.csv'}")
    if should_download:
        print(f"Download attempts: {downloads_attempted}")
        print(f"New PDFs downloaded: {downloads_succeeded}")
        print(f"PDFs available in manifest: {pdfs_available}")
    else:
        print("PDF downloads skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
