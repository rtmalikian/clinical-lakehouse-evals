# Clinical Lakehouse Evals

A local-first clinical data + AI evaluation lakehouse. It ingests synthetic
clinical notes and encounters into a Delta Lake medallion architecture
(bronze → silver → gold), extracts structured clinical entities with
citation grounding, evaluates the extraction with a threshold-gated harness,
and runs a data-quality agent whose fixes require human approval.

**Honest framing:** this project mirrors Databricks platform patterns
locally — Delta Lake storage, medallion layers, Unity-Catalog-style
governance, MLflow tracking, and a Databricks-Apps-style dashboard — using
open-source Delta Lake (PySpark/delta-spark or delta-rs) and MLflow. It
runs without a Databricks workspace, and the mapping table below shows the
workspace equivalent of every component. It does not claim Databricks
workspace experience.

## Why this exists

Clinical AI fails in two places: the data underneath it, and the
evaluation around it. This platform treats both as one system:

- **Data quality is enforced, not assumed.** Silver enforces schemas,
  parses dates, deduplicates, and redacts PHI. Rows that fail go to
  quarantine tables with reasons — never silently dropped.
- **Extraction is structured and grounded.** Every diagnosis, medication,
  and lab must validate against a pydantic schema and cite a verbatim span
  of the source note. Ungrounded output is quarantined.
- **Evaluation gates releases.** The harness scores extractor versions
  against ground truth (precision/recall/F1, groundedness, PHI leakage,
  coverage) and fails the run when thresholds or the regression margin
  are missed.
- **Agents propose, humans dispose.** The data-quality agent inspects
  failed checks and proposes fixes, but nothing is applied without a
  recorded human approval. Rejections are logged and change later
  proposal ordering.

## Architecture

```mermaid
flowchart LR
    GEN[Synthetic generator<br/>seeded, fault-injecting] --> B1[bronze.encounters]
    GEN --> B2[bronze.notes]
    B1 --> S1[silver.encounters]
    B2 --> RED[PHI redaction guardrail] --> S2[silver.notes]
    S1 --> Q[Quality checks<br/>ops.quality_checks]
    S2 --> Q
    S1 --> F[gold.encounter_features]
    S2 --> EX[Structured extraction<br/>v1 baseline / v2 candidate<br/>TF-IDF citation grounding]
    EX --> G[gold.extracted_entities]
    EX --> GQ[gold.extraction_quarantine]
    B2 --> L[gold.eval_labels<br/>ground truth, eval only]
    G --> EV[Eval harness<br/>F1 · groundedness · PHI · regression gate]
    L --> EV
    EV --> ML[MLflow runs<br/>params · metrics · artifacts]
    Q --> AG[DQ agent<br/>propose → human approval → apply → self-check]
    AG --> S1
    G --> APP[Dashboard app<br/>catalog · checks · evals]
    Q --> APP
    EV --> APP
```

### Databricks mapping

| This project (local) | Databricks workspace equivalent |
|---|---|
| Delta tables under `lakehouse/clinical_dev/<schema>/<table>` | Unity Catalog tables `clinical_dev.<schema>.<table>` |
| `_catalog.json` registry (owner, description, tags, lineage) | Unity Catalog governance + lineage |
| PySpark + delta-spark layer (`SparkDeltaLayer`) | Databricks Runtime / serverless Spark |
| delta-rs layer (`LocalDeltaLayer`) | Same Delta format, JVM-free local execution |
| Bronze/silver/gold medallion + quarantine tables | Lakeflow Declarative Pipelines (DLT) expectations |
| `quality.py` checks → `ops.quality_checks` | Data quality monitoring / DLT expectations |
| MERGE upserts + Delta time travel (`versionAsOf`) | Delta Lake MERGE / time travel on Unity Catalog tables |
| MLflow file-store runs (`mlruns/`) | Databricks MLflow experiment tracking |
| Extractor routing v2 → v1 fallback | Model Serving endpoint with fallback version |
| `app/` WSGI dashboard + `app.yaml` | Databricks Apps |
| `databricks.yml` bundle descriptor | Databricks Asset Bundles deployment |

### AI integration

- **Retrieval grounding:** a TF-IDF index over note sentences retrieves the
  supporting span for each extracted entity; a citation counts only if it
  occurs verbatim in the source note.
- **Structured extraction:** pydantic schemas for diagnoses (ICD-10-like
  codes, negation flags), medications (dose), and labs (value/unit), each
  with confidence and citation. Two extractor versions simulate a
  prompt/model upgrade: v1 is a phrase-matching baseline; v2 adds
  abbreviation expansion, negation handling, and lab parsing.
- **Evaluation:** per-entity precision/recall/F1 against generator ground
  truth, groundedness, PHI-leakage rate, and coverage — with thresholds
  enforced in code and a regression gate (v2 must beat v1 F1 by ≥ 0.05).
- **Agent loop:** the DQ agent lists failed checks, proposes fixes
  (impute encounter type, drop duplicates, quarantine bad rows), waits for
  human approval, applies, re-runs checks, and escalates what still fails.
- **Guardrails:** PHI redaction before silver, quarantine on leakage,
  schema validation on every extraction, no free-text clinical output.
- **Observability:** an audit table records every stage, actor (system /
  agent / human), and row count; eval runs carry params, metrics, and
  report artifacts.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[spark,tracking,dev]"   # or: pip install -e ".[dev]" for the JVM-free path

# Full pipeline + evals + DQ-agent demo + dashboard
python scripts/run_pipeline.py --engine auto

# Eval gate only (exits non-zero on failure)
python scripts/run_evals.py --engine auto

# Tests
pytest

# Dashboard app
python app/app.py   # http://127.0.0.1:8000
```

`--engine auto` prefers PySpark + delta-spark when a JDK is available and
falls back to delta-rs otherwise. Both engines write real Delta Lake
tables with MERGE and time travel; the pipeline code is identical.

## Eval results

Measured on the seeded synthetic dataset (240 notes, seed 42), identical
on both execution engines (delta-spark/PySpark and delta-rs), tracked in
MLflow:

| Metric | v1 baseline | v2 candidate | Gate |
|---|---|---|---|
| Diagnosis F1 | 0.50 | 0.89 | — |
| Medication F1 | 1.00 | 1.00 | — |
| Lab F1 | 0.00 | 1.00 | — |
| Entity F1 (mean) | 0.50 | **0.96** | ≥ 0.85 |
| Groundedness | 1.00 | 1.00 | ≥ 0.95 |
| PHI leakage rate | 0.00 | 0.00 | = 0 |
| Extraction coverage | 1.00 | 1.00 | ≥ 0.90 |
| Regression gain (v2 − v1) | — | **+0.46** | ≥ 0.05 |

The v1 baseline fails the gate by design (it cannot expand abbreviations,
handle negation, or parse labs); v2 clears every threshold. Diagnosis F1
stays below 1.0 because the generator deliberately uses paraphrases
outside the extractor's vocabulary — the eval rewards real coverage, not
a shared closed vocabulary. Reproduce with `python scripts/run_evals.py`.

## Data

All data is synthetic and generated in-repo (`synthetic.py`, seeded):
invented patients (`SYN-P-*`), template notes, and deliberately injected
faults (impossible dates, missing encounter types, duplicates, PHI-like
tokens) so quality checks, quarantine, and the DQ agent have real work.
No real patient data is used anywhere.

## Layout

```
src/clinical_lakehouse/
  config.py        catalog layout, thresholds, model routing
  synthetic.py     seeded synthetic data + fault injection + ground truth
  schemas.py       pydantic models for every layer
  redaction.py     PHI guardrail
  retrieval.py     TF-IDF retrieval + citation verification
  extraction.py    v1/v2 structured extractors + routing
  lakehouse.py     Delta execution layer (Spark / delta-rs)
  catalog.py       Unity-Catalog-style registry + lineage
  quality.py       silver data-quality checks
  pipeline.py      medallion pipeline bronze -> silver -> gold
  evals.py         evaluation harness + regression gate
  agent.py         DQ agent with human approval gate
  observability.py audit trail + MLflow/local tracking
  dashboard.py     dashboard data + HTML rendering
app/               dashboard app (Databricks Apps pattern)
scripts/           run_pipeline.py, run_evals.py
tests/             transforms, extraction, evals, agent approval flow
databricks.yml     asset-bundle deployment descriptor (mapping)
```

## Author

Raphael Malikian — healthcare founder/operator (MBBS, BSc, family medicine
residency) building clinical AI: LLM evaluation, red-teaming, and safety
systems. GitHub: https://github.com/rtmalikian
