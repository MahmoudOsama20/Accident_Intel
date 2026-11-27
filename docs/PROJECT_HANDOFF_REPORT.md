# Accident-Intel — Architecture Handoff Report for an AI Assistant

**Generated:** 2026-11-26  
**Repository:** `/home/ma7moud-5aled/Projects/Accident_Intel`  
**Branch / HEAD:** `main` / `bab108e old reasoning structure`  
**Purpose of this document:** give another chat assistant enough verified context to understand the project architecture, distinguish implemented behavior from documentation claims, and safely propose or implement changes.

> Rule for the next assistant: **treat source code and tests as the source of truth**. Several docs under `.agents/tasks/`, `README.md`, and other notes are stale relative to the current code. There are also pre-existing uncommitted edits; do not overwrite them without inspecting the diff first.

---

## 1. Executive summary

Accident-Intel is a Python FastAPI backend plus React/Vite frontend for analyzing traffic-accident videos. It performs:

1. Vehicle tracking on uploaded video.
2. Vision-language description of sampled frames.
3. Traffic-law retrieval from a local corpus using hybrid/dense/BM25 RAG.
4. Liability reasoning over the vision report and retrieved laws.
5. Persistence of intermediate/final results in SQLite and on-disk artifacts.
6. A separate, mostly independent car-damage/cost-estimation workflow using YOLO segmentation and rule/agent-based pricing.

The system is **not a finished production system**. It has real model adapters, but also mock modes, fallback outputs, in-process background work, validation-heavy but correctness-light reasoning checks, and no measured end-to-end benchmark. Some reported metrics discussed previously — `0.8853` mask IoU and `100%` reasoning accuracy — are **not supported by this repository**.

---

## 2. High-level topology

```text
Browser (React/Vite, port 5173)
    │
    │ /api/* proxied by Vite
    ▼
FastAPI app (src/api/main.py)
    │
    ├── accidents router ── upload/analyze/status/report endpoints
    │       └── accident_service.run_analysis_pipeline()
    │             ├── tracking_service
    │             ├── vlm_service
    │             ├── law_service
    │             └── reasoning_service
    │
    ├── damage router ── damage upload/analyze/estimate/corrections
    │       └── damage_service + src/car_damage_cost/*
    │
    ├── laws router
    └── cost router

Persistence:
    data/accident_intel.db
    data/accidents/<accident_id>/*          videos, tracked videos, trajectories, frames
    data/damage/<assessment_id>/*           damage images
    out/damage/<assessment_id>/*            overlays/debug artifacts
    data/rag_out/* or configured path      Chroma index
```

### Important runtime detail

At the time of the last verification:

- FastAPI was running directly on `http://127.0.0.1:8001` and `/api/health` returned `200`.
- The Vite dev server was on `http://127.0.0.1:5173`.
- `frontend/vite.config.ts` proxies `/api` to `http://127.0.0.1:8000` unless `API_PROXY_TARGET` is set.
- Therefore `curl http://127.0.0.1:5173/api/health` returned `500`, while direct API calls to `8001` worked.

If the frontend shows `Request failed with status code 500` during New Video Analysis, check this port mismatch first.

Correct frontend start command when the API is on 8001:

```bash
cd frontend
API_PROXY_TARGET=http://127.0.0.1:8001 npm run dev
```

Alternative documented API port:

```bash
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Keep `VITE_API_BASE_URL` empty in `frontend/.env.local` when relying on Vite proxying.

---

## 3. Repository map

### Backend Python packages

| Path | Responsibility |
|---|---|
| `src/api/main.py` | FastAPI app factory, CORS, router mounting, `/health` and `/api/health`, startup DB/schema init, recovery of interrupted jobs. |
| `src/api/config.py` | Central `Settings` model loaded from environment / `.env`; resolves data, model, RAG, and API paths. |
| `src/api/dependencies.py` | Cached `get_settings()` and DB dependency. |
| `src/api/models.py` | SQLite schema and CRUD for accident records and damage assessments. |
| `src/api/model_cost/usage.py` | Model/token usage accounting. |
| `src/api/routers/accidents.py` | Accident CRUD, upload, analyze trigger, status, video, tracking, description/VLM, laws, report/liability. |
| `src/api/routers/damage.py` | Damage assessment upload, list/get/delete, corrections, legacy estimate, images/overlays. Mounted twice: `/api/damage` and `/api/damage-assessments`. |
| `src/api/routers/laws.py` | Traffic-law browse/detail endpoints. |
| `src/api/routers/cost.py` | Repair-cost endpoint used by the frontend cost view. |
| `src/api/services/accident_service.py` | Sequential in-process pipeline: tracking → VLM → laws → reasoning. Uses a module-level `Lock` to serialize inference jobs. |
| `src/api/services/tracking_service.py` | Adapter around vehicle tracking. |
| `src/api/services/vlm_service.py` | Adapter around vision-language description; handles local/API backend selection and backend info. |
| `src/api/services/law_service.py` | Retrieval adapter for traffic laws. |
| `src/api/services/reasoning_service.py` | Reasoning adapter, mocked report, strict response validation, citation/track-ID validation. |
| `src/api/services/damage_service.py` | Runs damage assessment and collects overlay artifacts. |

### Domain modules

| Path | Responsibility |
|---|---|
| `src/vehicle_tracking/` | YOLO/ByteTrack-style vehicle tracking, trajectory JSON, tracked video output. |
| `src/video_understanding/` | Frame sampling and VLM prompt/adapters. `prompts.py` explicitly asks the model to describe only visible facts and write `unclear` for ambiguous details. |
| `src/rag/` | Corpus ingestion and retrieval. Includes dense/BM25/hybrid modes and reranking. |
| `src/reasoning/reasoning_accident.py` | Two-stage reasoning implementation: fact extraction followed by liability report generation. Prompts request evidence-grounded output and citations. |
| `src/car_damage_cost/` | Damage segmentation, damage-to-part mapping, coverage calculation, repair pricing, report formatting, visualization. |
| `src/perception/`, `src/utils/`, `src/ui/`, `src/accident_intel/` | Supporting utilities and legacy/helper code. Confirm exact usage before deleting or refactoring. |

### Frontend

| Path | Responsibility |
|---|---|
| `frontend/src/pages/NewAnalysisPage.tsx` | Video upload/settings/start-analysis page. Calls `/api/health`, `uploadVideo()`, `triggerAnalysis()`. |
| `frontend/src/pages/Dashboard.tsx`, `HistoryPage.tsx`, `AnalysisResultsPage.tsx` | Main analysis views. |
| `frontend/src/pages/DamageAssessmentPage.tsx`, `DamageReportsPage.tsx` | Damage workflow UI. |
| `frontend/src/pages/TrafficLawsPage.tsx`, `TrafficLawDetailPage.tsx` | Law browsing. |
| `frontend/src/services/apiClient.ts` | Axios client. `VITE_USE_MOCK=true` enables demo mode; otherwise live API is used. |
| `frontend/src/services/accidentService.ts` | Maps backend snake_case payloads to frontend UI models. Important: `raw.confidence` becomes `confidenceLevel`, and many evidence arrays are set to `[]`. |
| `frontend/src/services/damageService.ts` | Damage API calls and response mapping. |
| `frontend/src/components/analysis/*` | Results rendering, including `LiabilityReport.tsx`. |
| `frontend/src/components/upload/*` | Video upload/preview components. |
| `frontend/vite.config.ts` | `/api` proxy configuration using `API_PROXY_TARGET || http://127.0.0.1:8000`. |

---

## 4. End-to-end video analysis flow

### 4.1 UI entry point

`NewAnalysisPage.tsx`:

1. Calls `usePipelineHealth()` → `GET /api/health`.
2. Reads saved video backend from `settingsService` (`auto`, `local`, or `openai`).
3. Uploads through `uploadVideo(file, metadata)`.
4. Receives `id` and `status`.
5. Calls `triggerAnalysis(id, videoBackend)`.
6. Navigates to results/status and polls.

### 4.2 Upload

Endpoint: `POST /api/accidents/upload`, implemented in `src/api/routers/accidents.py`.

- Validates extension and size against `settings.max_upload_mb`.
- Creates an accident record in SQLite.
- Writes the file to `data/accidents/<id>/video-<uuid>.mp4`.
- Returns the accident record with status `uploaded`.

Direct verification during the previous session returned `201 Created`.

### 4.3 Trigger analysis

Endpoint: `POST /api/accidents/{accident_id}/analyze?video_vlm_api=...`.

- Scheduled via FastAPI `BackgroundTasks`.
- Returns `AnalysisStatus` immediately.
- Actual work happens after the HTTP response, in-process.
- `src/api/services/accident_service.py` serializes all inference jobs with a module-level `threading.Lock`.

Important: background task exceptions do **not** become HTTP 500 responses. They are caught, written into the accident record as `status='failed'`, `failed_stage`, and `error`, and exposed by status/detail endpoints. A browser-visible 500 is more likely from the synchronous upload/analyze call or the Vite proxy.

### 4.4 Pipeline stages

Implemented in `run_analysis_pipeline()`:

1. **Tracking**  
   Writes trajectory JSON and likely a tracked MP4. Status progresses through tracking stages.

2. **VLM scene description**  
   Samples evenly spaced frames and calls the selected video VLM backend. Prompt asks for scene overview, road users, sequence of events, and explicit `unclear` statements.

3. **Law retrieval / RAG**  
   Retrieves relevant New York VTL passages from the configured corpus. Supports dense, BM25, and hybrid modes with optional reranking.

4. **Reasoning**  
   Generates a liability report. `src/reasoning/reasoning_accident.py` uses a two-stage structure:
   - Fact extraction from the VLM report.
   - Final report generation constrained to retrieved law excerpts.
   Prompts request that every cited legal point use a law section and that missing facts be listed.

5. **Persistence**  
   Results are written immediately after each stage to the `accidents` row’s JSON data. Partial results remain available after failures.

6. **Polling / rendering**  
   Frontend polls:
   - `GET /api/accidents/{id}/status`
   - `GET /api/accidents/{id}/report`
   - `GET /api/accidents/{id}/liability`

### 4.5 Reasoning validation

`src/api/services/reasoning_service.py` validates structure, not factual correctness:

- Requires schema fields: `overall_assessment`, `overall_level`, `vehicle_assessments`, `violations`, `limitations`, `confidence`.
- Rejects citations to law sections not present in retrieved law IDs.
- Rejects unknown vehicle/track IDs.
- Rejects malformed JSON or structurally invalid model responses.

It does **not** verify that a narrative claim is entailed by a specific frame, timestamp, or tracked-object observation.

---

## 5. Damage and cost workflow

The damage workflow is separate from the video analysis pipeline.

### 5.1 Flow

```text
Upload damage images
    → create damage_assessments row
    → YOLO damage segmentation
    → compute damage coverage
    → map damage to vehicle parts
    → estimate repair costs
    → save overlays/debug images
    → allow corrections
```

### 5.2 Key files

| Path | Responsibility |
|---|---|
| `src/car_damage_cost/yolo_wrapper.py` | Runs segmentation models. `iou` here is an NMS threshold, not an evaluation IoU. |
| `src/car_damage_cost/mapping.py` | Computes `coverage = intersection / damage_area`; maps damage masks to parts. |
| `src/car_damage_cost/pipeline.py` | Orchestrates damage analysis and rounds coverage values. |
| `src/car_damage_cost/config.py` | Weight paths, `parts_iou = 0.7`, price path handling. |
| `src/car_damage_cost/viz.py` | Writes segmentation overlays via `save_debug`. |
| `src/car_damage_cost/pricing.py` / price agent code | Rule tables and optional internet-based price lookup. |
| `src/api/routers/damage.py` | HTTP API for the workflow. |

### 5.3 Known damage-path issues

- `src/api/routers/damage.py` has a hardcoded `confidence: 0.90` around line 96.
- `src/api/routers/damage.py` returns identical fallback results when analysis fails, around lines 305–338.
- Four existing damage assessments are fallback placeholders with the same failure note: missing `/home/.../data/prices.json`.
- All 25 stored damaged parts had `confidence = 0.9`; this is a contract default/fallback, not a measured accuracy.
- Duplicate source image hashes produce byte-identical overlays across different case IDs.
- There is no labeled ground-truth mask set and no mask-IoU evaluator. The code computes **coverage**, not IoU.
- `0.8853` is not a supported mask-IoU metric. The only near-match in the repository is `0.8853805661201477` in a vehicle trajectory JSON, where it is a tracking confidence.

---

## 6. API endpoint inventory

### Accidents

```text
GET    /api/accidents/
POST   /api/accidents/
POST   /api/accidents/upload
POST   /api/accidents/{accident_id}/video
GET    /api/accidents/{accident_id}/video
POST   /api/accidents/{accident_id}/analyze
GET    /api/accidents/{accident_id}
DELETE /api/accidents/{accident_id}
GET    /api/accidents/{accident_id}/status
GET    /api/accidents/{accident_id}/tracking
GET    /api/accidents/{accident_id}/description
GET    /api/accidents/{accident_id}/vlm
GET    /api/accidents/{accident_id}/laws
GET    /api/accidents/{accident_id}/report
GET    /api/accidents/{accident_id}/liability
```

### Damage

Mounted under both `/api/damage` and `/api/damage-assessments`:

```text
POST   /upload
GET    /
GET    /images/{assessment_id}/{filename}
GET    /{assessment_id}
DELETE /{assessment_id}
POST   /{assessment_id}/corrections
POST   /legacy
POST   /{assessment_id}/images
POST   /{assessment_id}/estimate
```

### Laws / cost / health

```text
GET    /api/laws/
GET    /api/laws/{section_id}
GET    /api/cost/analysis
GET    /health
GET    /api/health
```

---

## 7. Persistence model

### SQLite

Database: `data/accident_intel.db`.

Primary tables observed:

1. `accidents`
   - `id`, `status`, `created_at`, `video_path`, maybe `video_filename`.
   - JSON blob/data fields for tracking, VLM description, laws, report, liability, trajectories.
   - Failure fields such as `failed_stage` and `error` are stored inside the JSON data structure.
   - Query example used previously:
     ```sql
     SELECT id, status,
            json_extract(data,'$.failed_stage') AS failed_stage,
            substr(json_extract(data,'$.error'),1,500) AS error
     FROM accidents
     WHERE status='failed';
     ```

2. `damage_assessments`
   - Assessment metadata, images, damaged parts, costs, notes, overlays, corrections.

3. Model usage table from `src/api/model_cost/usage.py`.

### On-disk artifacts

- `data/accidents/<accident_id>/video-<uuid>.mp4`
- `data/accidents/<accident_id>/<accident_id>_tracked.mp4`
- `data/accidents/<accident_id>/<accident_id>_trajectories.json`
- `data/damage/<assessment_id>/...`
- `out/damage/<assessment_id>/...`
- `outputs/rag_outputs/...`

### Configured corpus / index

- `data/traffic_laws/` contains law source material.
- `settings.rag_out_dir` contains the Chroma index and retrieval artifacts.

---

## 8. Configuration and provider modes

Always inspect `.env.example` and `src/api/config.py` for the exact current names. Do not print real secret values.

### Important mode flags

```text
TRACKING_MOCK
VLM_MOCK
RAG_MOCK
REASONING_MOCK
```

During the last verification, these were all `false` in the active `.env`.

### Video/VLM selection

```text
VIDEO_VLM_API=auto|local|openai
VIDEO_VLM_BASE_URL
VIDEO_VLM_MODEL
VLM_API
VLM_BASE_URL
VLM_MODEL
```

`src/api/config.py` uses aliases so video-specific variables take precedence over older `VLM_*` ones.

### Reasoning

```text
OPENAI_API_KEY
OPENAI_BASE_URL
REASONING_MODEL
REASONING_MAX_TOKENS
REASONING_FACT_MAX_TOKENS
```

Defaults in `src/api/config.py` include `REASONING_MODEL=openai/gpt-oss-120b`, `REASONING_MAX_TOKENS=4096`, and `REASONING_FACT_MAX_TOKENS=4096`. Earlier failures in the DB show that insufficient `max_tokens` and API/base-URL misconfiguration have caused real reasoning failures.

### RAG

```text
RAG_MODE
RAG_RERANK
RAG_CORPUS_DIR
RAG_OUTPUT_DIR
```

Modes include dense, BM25, and hybrid. The health endpoint last reported `mode=hybrid`, `rerank=true`, `corpus_available=true`.

### Damage / cost

```text
CONF_THRESHOLD
IOU_THRESHOLD
PARTS_IOU
PRICE_PATH
```

`parts_iou` defaults to `0.7`. `IOU_THRESHOLD` is for YOLO NMS, not model evaluation.

### Other

```text
DATA_DIR
DB_PATH
MAX_UPLOAD_MB
CORS_ORIGINS
CORS_EXTRA_ORIGIN_PATTERN
```

---

## 9. Tests and evaluation

### Tests

Run backend tests with the project virtual environment:

```bash
cd /home/ma7moud-5aled/Projects/Accident_Intel
.venv/bin/python -m pytest -q
```

The system Python lacks `cv2`; do not use plain `python -m pytest` unless the environment is installed correctly.

Observed result during the last session:

```text
.venv/bin/python -m pytest -q tests/test_reasoning_provider.py tests/test_pipeline_configuration.py tests/test_video_pipeline.py
50 passed in 9.24s
```

Tests generally replace inference/provider boundaries with test doubles. They do not download weights or call paid APIs.

### Evaluation assets

- `evaluation/rag_evaluation/ragas.py` — RAGAS evaluator for RAG metrics only.
- `evaluation/rag_evaluation/ragas_testset.jsonl` — RAG test set with references and retrieved context IDs.
- Metrics include faithfulness/answer relevance/context precision/recall-style RAG measures.
- There is **no reasoning accuracy evaluator**, no labeled legal-reasoning dataset, and no reasoning score stored in the DB.
- There is **no VLM event-recall benchmark**, no labeled event dataset, and no `52%` missed-event measurement.

### Documentation caveat

`ON_PREMISE_COST_ANALYSIS_README.md` states that no end-to-end benchmark was available and lists event recall as a future measurement. It also notes that `weights/` contains download descriptions/URLs, not actual model binaries.

---

## 10. Verification history — claims to be careful about

### “Mask IoU = 0.8853”

Unsupported.

- No mask-IoU evaluator exists.
- No ground-truth damage masks exist.
- Damage code computes `coverage = intersection / damage_area`.
- `iou` appears only as YOLO NMS and part-matching parameters.
- The only near-match is a tracking confidence in a trajectory JSON, unrelated to damage masks.

### “Every Reasoning case scored 100%”

Unsupported.

- No reasoning accuracy evaluator exists.
- Stored `reasoning.confidence` values varied in the DB (`0.6`, `0.32`, `0.9`, `0.5`, etc.).
- The UI displays model-reported confidence as a percentage via `Math.round(confidenceLevel * 100)`; that is not accuracy.
- Validation tests passing is not the same as reasoning correctness.
- Mock reasoning confidence is hardcoded at `0.72`.
- If an external artifact shows `100%`, ask for the exact screenshot/CSV/terminal output before attributing it.

### “The video model misses 52% of events”

Unsupported.

- No `52%`, `0.52`, event-recall result, or VLM benchmark exists in the repo.
- Docs explicitly say event recall is future work.

### “Nothing forces report statements to trace back to evidence”

Mostly true, but overstated.

- Prompts instruct evidence-grounded output and citations.
- API validation rejects invented law citations and unknown track IDs.
- But `overall_assessment` is free text with only a non-empty check.
- No per-claim timestamp/frame/track linkage exists.
- Frontend maps `evidence` arrays to `[]`.
- README lists per-claim source-video timestamps as future work.

More accurate wording:

> The system encourages evidence-grounded outputs and validates some law/track references, but it does not mechanically require every report statement to trace to a specific timestamp, frame, or evidence item.

---

## 11. Current working-tree state

Pre-existing uncommitted modifications at report generation:

```text
 M .env.example
 M src/api/README.md
 M src/api/config.py
 M src/api/services/reasoning_service.py
 M src/rag/retrieval/analyze_accident.py
 M src/reasoning/reasoning_accident.py
 M tests/test_pipeline_configuration.py
 M tests/test_reasoning_provider.py
 M tests/test_video_pipeline.py
?? .vscode/
```

Do not assume these are disposable. Inspect with:

```bash
git diff -- <path>
```

---

## 12. Operating instructions for the next assistant

1. **Read code before changing anything.** Docs are stale.
2. **Use `.venv/bin/python`** for Python commands.
3. **Do not expose secrets.** Read key names, never print values from `.env`.
4. **Avoid running real-model jobs without confirmation.** They may use GPU, network, and paid APIs.
5. **Prefer test doubles** for reproduction unless the user explicitly wants a real end-to-end run.
6. **Check API port before debugging frontend 500s.** If API is on 8001, restart Vite with `API_PROXY_TARGET=http://127.0.0.1:8001`.
7. **Treat model confidence as confidence, not accuracy.**
8. **Treat fallback outputs as invalid results.** Do not benchmark against them.
9. **If adding evaluation**, first define the dataset and evaluation target; do not infer metrics from production records.
10. **After creating test records**, delete them through the API or clean the DB deliberately.

---

## 13. Likely task entry points

| User request | Start here |
|---|---|
| Fix New Analysis 500 | `frontend/vite.config.ts`, running API/Vite ports, `src/api/main.py` |
| Add report traceability | `src/api/schemas/accident.py`, `src/reasoning/reasoning_accident.py`, `src/api/services/reasoning_service.py`, `frontend/src/services/accidentService.ts` |
| Add real mask IoU evaluation | labeled masks + new evaluator script + damage API schema; do not reuse `coverage` |
| Add reasoning accuracy evaluation | labeled legal-reasoning dataset + evaluator + DB/API field; RAGAS alone is insufficient |
| Replace BackgroundTasks with durable queue/workflow | `src/api/routers/accidents.py`, `src/api/services/accident_service.py` |
| Fix misleading damage confidence/fallbacks | `src/api/routers/damage.py`, `src/api/schemas/*`, damage tests |
| Make deployment local-only/no-API | `src/api/config.py`, VLM/reasoning/price adapters, health endpoint, docs |
| Update stale docs | `README.md`, `ON_PREMISE_COST_ANALYSIS_README.md`, `src/api/README.md`, `.agents/tasks/*` |

---

## 14. Open questions to ask the user before major work

1. Target deployment: local-only/on-premise, hosted APIs, or hybrid?
2. Target jurisdiction for laws: New York VTL as current corpus, or another jurisdiction?
3. Is durability required for analysis jobs, or is in-process `BackgroundTasks` acceptable?
4. Is human review required before liability reports are shown as final?
5. Where should evaluated ground truth come from: human annotation, historical cases, synthetic data, or external dataset?
6. Should damage cost estimates use a maintained local price catalog instead of internet lookup/fallback tables?
7. Should every report claim include frame/timestamp/track references in the UI?

---

## 15. Bottom line

The project has a coherent architecture and working adapters for tracking, VLM, RAG, reasoning, and damage estimation, but it is closer to a **prototype with real inference paths** than a validated production decision-support system. The next assistant should preserve current uncommitted work, verify behavior from code/tests, and avoid repeating unsupported metric claims.
