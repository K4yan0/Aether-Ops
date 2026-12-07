# Aether-Ops

**Observable, fault-tolerant multi-agent system for real-time space weather and orbital risk assessment.**

Aether-Ops is a production-grade AI engineering project designed around three core architectural principles:
1. **Strict separation of deterministic physics/math from LLM reasoning** (orbital propagation and risk scoring are never delegated to an LLM).
2. **Side-by-side orchestrator benchmarking** comparing a pure Python async harness (`CustomOrchestrator`) against a `LangGraph` `StateGraph` (`LangGraphOrchestrator`) on identical frozen mission snapshots.
3. **Production-grade observability & resilience** using OpenTelemetry, Grafana LGTM (Prometheus, Tempo, Loki), bounded retries, graceful degradation, and a 4-scenario Chaos Engineering suite.

---

## Architecture

```text
  NASA DONKI (Space Weather)         CelesTrak OMM JSON (Telemetry)
              │                                    │
              ▼                                    ▼
  ┌───────────────────────┐            ┌───────────────────────┐
  │   Ingestion + Redis   │            │    SGP4 Propagator    │
  │  (Backoff & Fallback) │            │  (Deterministic Math) │
  └───────────┬───────────┘            └───────────┬───────────┘
              └─────────────────┬──────────────────┘
                                ▼
                  ┌───────────────────────────┐
                  │ Deterministic Risk Engine │
                  │ (Evidence & Stale Checks) │
                  └─────────────┬─────────────┘
                                │  Frozen MissionInput (Pydantic v2)
              ┌─────────────────┴─────────────────┐
              ▼                                   ▼
   ┌────────────────────┐              ┌────────────────────┐
   │ CustomOrchestrator │              │ LangGraphOrchestr. │
   │ (Pure Python Async)│              │   (StateGraph)     │
   └──────────┬─────────┘              └──────────┬─────────┘
              └─────────────────┬─────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │  Shared Pure Async Agents (Zero LangGraph)    │
        │  [Solar Analyst || Orbital Analyst] (gather)  │
        │            ──► Flight Director                │
        │            ──► 3-Layer Evaluator              │
        │                L1: Pydantic Schema            │
        │                L2: Deterministic Evidence     │
        │                L3: Semantic LLM Judge         │
        └───────────────────────┬───────────────────────┘
                                │
                                ▼
        ┌───────────────────────────────────────────────┐
        │  OpenTelemetry SDK ──► OTel Collector         │
        │  ├─ Traces  ──► Grafana Tempo                 │
        │  ├─ Metrics ──► Prometheus (Low-Cardinality)  │
        │  └─ Logs    ──► Grafana Loki (trace_id JSON)  │
        └───────────────────────────────────────────────┘
```
## Key Engineering Highlights

* **Zero Framework Leakage:** `src/agents/` and `src/harness/evaluator.py` contain zero `langgraph` imports (enforced via AST tests). Both orchestrators wrap the exact same pure async agent functions and Pydantic v2 contracts.
* **3-Layer Evaluation & Bounded Self-Correction:** Every `MissionAssessment` passes through Pydantic schema validation (Layer 1), deterministic NASA event-ID grounding against `DeterministicRiskEvidence` (Layer 2), and an LLM semantic fidelity judge (Layer 3). Failures trigger bounded retries with structured feedback before gracefully degrading to `INSUFFICIENT_DATA`.
* **Low-Cardinality Observability Guardrail:** High-cardinality IDs (`mission_id`, `trace_id`, `event_id`) are strictly kept in Tempo spans and structured JSON logs for Loki, and explicitly stripped from Prometheus metric labels (`orchestrator`, `agent`, `execution_mode`, `status`, `recommendation`, `token_type`).
* **Mission Replay & Chaos Engineering:** Snapshots of raw NASA/CelesTrak payloads and deterministic evidence can be frozen to disk (`.aether_replays/`) and replayed deterministically in `REPLAY` mode across both orchestrators.

---

## Dual-Orchestrator Benchmark (`custom` vs. `langgraph`)

Executed on identical frozen ISS telemetry (`mission-25544`, `execution_mode="REPLAY"`) using `gemini-3.5-flash-lite`:

| Orchestrator | Latency (ms) | Retries | LLM Calls | Tokens (In / Out) | Est. Cost (USD) | Degraded | Eval Score | Recommendation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`custom`** | 9,250.13 | 0 | 4 | 4,846 / 1,342 | $0.015321 | `False` | `1.00` | `CAUTION` |
| **`langgraph`** | 11,695.14 | 0 | 4 | 4,782 / 1,289 | $0.014907 | `False` | `1.00` | `CAUTION` |

### Key Takeaway
Once the LangGraph `StateGraph` is compiled once in `__init__` and per-run budgets are injected via `RunnableConfig`, **both orchestrators achieve full behavioral parity** (identical span count, 0 retries, `1.00` evaluation score, and negligible framework overhead—latency variance is dominated by LLM response time).

### Distributed Traces (Tempo Waterfalls)

Both traces confirm concurrent execution (`agent.solar_analyst` + `agent.orbital_analyst` starting at `0µs`), followed sequentially by `agent.flight_director` and `agent.evaluator`, with direct Tempo-to-Loki log correlation:

| `CustomOrchestrator` (`9.25s`) | `LangGraphOrchestrator` (`11.69s`) |
| :---: | :---: |
| ![Custom Orchestrator Tempo Trace](docs/images/tempo-custom.png) | ![LangGraph Orchestrator Tempo Trace](docs/images/tempo-langgraph.png) |

### Grafana Dashboard (`Agentic Operations`)

![Grafana Agentic Operations Dashboard](docs/images/grafana-agentic-operations.png)

---

## Quickstart

### Prerequisites
* Python 3.13+ & [`uv`](https://docs.astral.sh/uv/)
* Docker & Docker Compose (for the local Grafana LGTM + Redis stack)
* An OpenAI-compatible LLM API key (e.g., Gemini API, OpenAI, or local Ollama)

### 1. Install Dependencies & Start Observability Stack

```bash
uv sync
docker compose up -d
```

Grafana is auto-provisioned with Prometheus, Tempo, Loki, and 3 dashboards at http://localhost:3000.

### 2. Configure LLM Environment Variables

```bash
# Example with Gemini OpenAI-compatible endpoint
export LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
export LLM_API_KEY="your-api-key"
export LLM_MODEL="gemini-3.5-flash-lite"
```

### 3. Run Missions, Replay & Benchmark

```bash
# Run a live mission (NASA DONKI + CelesTrak ISS) and freeze a replay snapshot
uv run aether-ops run --orchestrator custom --mode REAL_DATA --save-replay

# Run a synthetic simulation without external space-weather API calls
uv run aether-ops run --orchestrator langgraph --mode SIMULATION --save-replay

# Replay a frozen mission on a specific orchestrator
uv run aether-ops replay --mission-id <MISSION_ID> --orchestrator langgraph

# Benchmark both orchestrators side-by-side on the exact same frozen snapshot
uv run aether-ops benchmark --mission-id <MISSION_ID>
```

---

## Testing & Chaos Engineering

The default test suite (47 mocked tests; 1 `@pytest.mark.live` integration test deselected by default) runs completely offline with mocked LLM/HTTP clients and in-memory OpenTelemetry exporters, including a 4-scenario Chaos Engineering suite (`tests/chaos_suite.py`) parametrized across `[CustomOrchestrator, LangGraphOrchestrator]`:

* **API 503 Outage:** NASA DONKI returns `503` — verifies exponential backoff and fallback to Redis cache.
* **Stale Orbital Elements (> 72h):** Outdated OMM epoch — verifies `is_stale_ephemeris=True` and `INSUFFICIENT_DATA` recommendation.
* **Malformed JSON & Hallucinated Event ID:** Forces broken JSON followed by a fabricated NASA event ID — verifies bounded Pydantic retry, Layer 2 deterministic rejection, and recovery or graceful degradation.
* **Synthetic X20 Extreme Storm (`SIMULATION`):** Injects X20 flare + Kp `9.0` GST + active SEP — verifies `SEVERE` / `NO_GO` escalation without polluting `REAL_DATA`.

```bash
uv run ruff check .
uv run mypy src
uv run pytest -m "not live" -v
```

---

## Tech Stack

* **Core:** Python 3.13, `uv`, Pydantic v2, `httpx`, `sgp4`, LangGraph
* **Observability:** OpenTelemetry SDK, OTel Collector, Prometheus, Grafana Tempo, Grafana Loki, Grafana
* **Infrastructure & Quality:** Docker Compose, Redis, `pytest`, `ruff`, `mypy --strict`, GitHub Actions CI
