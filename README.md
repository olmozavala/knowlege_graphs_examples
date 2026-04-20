# Knowledge Graphs Examples

## Environment

Use the project Python environment before running scripts:

```bash
source /home/olmozavala/uv/envs/aieoas/bin/activate
```

## Fetch relevant papers

`scripts/fetch_relevant_papers.py` finds recent open-access papers that are
relevant to an existing research collection. The default topic is:

```text
effects of microplastics and nanoplastics on human health
```

The script uses PDFs already in the seed/output folders as context, searches
public scholarly indexes, ranks the results, downloads available open-access
PDFs, and writes reviewable metadata manifests.

### Quick start

Run the script with the default settings:

```bash
source /home/olmozavala/uv/envs/aieoas/bin/activate
python3 scripts/fetch_relevant_papers.py
```

By default, PDFs and manifests are saved to:

```text
/research2/osz09_data/mirco_nano_plastics_kg/papers/
```

To keep all outputs in this repository instead, pass a local output directory:

```bash
python3 scripts/fetch_relevant_papers.py --papers-dir papers
```

To preview the search and ranking without downloading PDFs:

```bash
python3 scripts/fetch_relevant_papers.py --dry-run --papers-dir papers
```

### What the script does

1. Reads seed PDFs from `--seed-dir` and `--papers-dir`.
2. Extracts text from the first few pages of each seed PDF.
3. Extracts seed terms and DOIs from that text.
4. Builds search queries around microplastics, nanoplastics, human health,
   toxicity, exposure, inflammation, oxidative stress, and related seed terms.
5. Searches OpenAlex and Europe PMC for open-access article candidates.
6. Deduplicates candidates by DOI, or by normalized title when no DOI exists.
7. Scores each candidate using:
   - required plastic-related and human-health context,
   - matches in the title, abstract, and keywords,
   - terms found in the seed PDFs,
   - topic-term overlap,
   - PDF availability,
   - citation count,
   - a small penalty for environment-only titles that do not mention human
     context.
8. Keeps candidates above `--min-score`, up to `--max-results`.
9. Downloads only PDF URLs marked as open access by the scholarly indexes.
10. Writes CSV and JSONL manifests for every kept candidate, including papers
    that did not have a downloadable PDF.

The script does not bypass publisher paywalls. If no open PDF URL is returned
by OpenAlex or Europe PMC, the paper remains in the manifest with
`download_status` set accordingly.

### Inputs

The main input is a directory of existing PDFs:

```bash
python3 scripts/fetch_relevant_papers.py --seed-dir papers
```

The script also reads PDFs already present in `--papers-dir`, so repeated runs
can use previously downloaded papers as additional seed context.

Text extraction uses `pdftotext` when available. If `pdftotext` is not
installed, the script falls back to the optional Python package `pypdf`.

### Outputs

The script writes the following files in `--papers-dir`:

- `retrieved_papers.csv`
- `retrieved_papers.jsonl`
- downloaded PDFs named with publication year, first author, title slug, and a
  short content hash.

The manifests include each candidate's score, title, DOI, year, authors,
journal, source indexes, landing URL, PDF URLs, citation count, keywords, score
notes, download status, local PDF path when available, and abstract.

### Useful options

```bash
# Increase the search/download size.
python3 scripts/fetch_relevant_papers.py --max-results 300 --download-limit 100

# Change the recent-literature window.
python3 scripts/fetch_relevant_papers.py --years-back 3

# Use an explicit lower publication year instead.
python3 scripts/fetch_relevant_papers.py --from-year 2020

# Search all years.
python3 scripts/fetch_relevant_papers.py --years-back 0

# Use a different topic.
python3 scripts/fetch_relevant_papers.py --topic "microplastics human lung inflammation"

# Lower or raise the relevance cutoff.
python3 scripts/fetch_relevant_papers.py --min-score 10

# Inspect more pages from each seed PDF.
python3 scripts/fetch_relevant_papers.py --seed-pages 5

# Add an email address to the OpenAlex user agent for polite API use.
python3 scripts/fetch_relevant_papers.py --email your.name@example.edu
```

Run the built-in help for the complete CLI:

```bash
python3 scripts/fetch_relevant_papers.py --help
```

## Hello-world BioBERT knowledge graph

`scripts/build_kg_biobert_hello_world.py` builds a small, inspectable graph
from the retrieved papers. It reads PDFs and `retrieved_papers.csv`, extracts a
few TF-IDF concepts per paper, embeds papers and concepts with BioBERT
`dmis-lab/biobert-base-cased-v1.2`, and creates a graph with:

- `Paper` nodes.
- `Concept` nodes.
- `MENTIONS` edges from papers to TF-IDF concepts.
- `CO_OCCURS_IN_PAPERS` edges for repeated concept co-mentions.
- `BIOBERT_SIMILAR_TO` edges from cosine similarity between BioBERT embeddings.

Run the default hello-world example:

```bash
source /home/olmozavala/uv/envs/aieoas/bin/activate
python3 scripts/build_kg_biobert_hello_world.py
```

Outputs are written to:

- `kg_outputs/biobert_hello_world/nodes.csv`
- `kg_outputs/biobert_hello_world/edges.csv`
- `kg_outputs/biobert_hello_world/kg.graphml`
- `kg_outputs/biobert_hello_world/kg.json`
- `kg_outputs/biobert_hello_world/summary.json`

For a faster smoke test:

```bash
python3 scripts/build_kg_biobert_hello_world.py \
  --max-papers 3 \
  --max-pages 1 \
  --concepts-per-paper 5 \
  --output-dir kg_outputs/biobert_hello_world_smoke \
  --device cpu
```
