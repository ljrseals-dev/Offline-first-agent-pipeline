# Offline-First AI R&D Pipeline Agent

**Five-stage research pipeline with exhaustive model search, local inference, and hardware-isolated code execution.**

```
① data_collection → ② model_selection → ③ training → ④ evaluation → ⑤ deployment
```

Every stage ends in a **quality gate** and a **human intervention point**.  
Failed samples are attributed and routed back to the responsible stage — never blindly restarted from the beginning.

```
 Ollama (local LLM)  ←→  agent.py  →  oxe cache (127.0.0.1:4479, SQLite)
                              │
                              ├── Brute Genius (exhaustive Cartesian search)
                              │
                              └── exec-sandbox QEMU microVM
                                  (no network · no host files)
```

---

## Why this exists

Modern AI research pipelines leak data, burn money on cloud search, and hide the failure loops that actually produce papers.  
This agent is the opposite:

| Property | Guarantee |
|---|---|
| **Offline-first** | All inference stays on Ollama. Web search only returns previously cached oxe results. |
| **Cost-capped search** | Brute Genius *must* call `plan()` before `launch()`. The plan is refused if estimated cost exceeds the ceiling. |
| **Hardware isolation** | Every line of agent-generated code runs inside a QEMU microVM with no network and no host filesystem. |
| **Contractual stages** | The five stages, gates, and feedback routes are taken directly from the published methodology (ai-pipeline2.html). |
| **Attribution routes** | Data issue → ① · Inductive bias → ② · Recipe/instability → ③ · Metric misalignment → ④ |

---

## Quick start

### 1. One-time online setup

```bash
# Clone / unzip this repository
cd offline-pipeline-agent

# Create venv and install
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Install system deps (QEMU) and prefetch microVM images
bash scripts/setup.sh

# Pull a local model
ollama pull llama3.2

# Seed the oxe search cache while you still have network
# Edit scripts/queries.txt first, then:
bash scripts/ingest.sh
```

### 2. Go offline and run

```bash
# Starts oxe in cache-only mode, then runs the agent
bash scripts/run_offline.sh "medical image segmentation nnU-Net"

# Or with human gates at every stage exit
bash scripts/run_offline.sh "medical image segmentation" --human-gates

# Dump the full pipeline state
bash scripts/run_offline.sh "robot control" --dump-state run.json
```

### 3. Verify isolation

```bash
EXEC_SANDBOX_OFFLINE=1 .venv/bin/python -c "
from agent import run_in_sandbox
print(run_in_sandbox('print(42)'))
"
```

---

## Architecture

### Stage contract

| # | Stage | Quality gate | On failure routes to |
|---|---|---|---|
| 1 | `data_collection` | `license_privacy_ok` | data_issue → ① |
| 2 | `model_selection` | `baseline_reproducible` | capacity_or_inductive_bias → ② |
| 3 | `training` | `loss_curve_ok` | recipe_or_instability → ③ |
| 4 | `evaluation` | `beats_baseline` | metric_misalignment → ④ |
| 5 | `deployment` | `slo_met` | slo_failure → ⑤ |

### Brute Genius integration (stage ②)

```python
# Always plan first
plan = brute_genius_plan(space, objective="linear_sum", max_cost_usd=0.50)
# Server refuses if estimated_cost > max_cost_usd

# Only then launch
launch = brute_genius_launch(plan["plan_id"])
candidates = brute_genius_results(plan["plan_id"], top_k=5)
```

The client is vendored under `brute_genius/` (source from [redesigned-fiesta](https://github.com/ljrseals-dev/redesigned-fiesta)).  
It talks to the FastMCP server **in-process** by default (shared plan store, zero network).  
Set `BRUTE_GENIUS_CHIP=h100` (or `a100` / `l40s`) when real accelerators are available.

### Sandbox contract

```python
out = run_in_sandbox(code, results_in={"task": "..."})
# Guest sees /home/user/results.json (injected)
# Guest may write results back to the same path
# No network, no host mounts, no secrets
```

---

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Local LLM endpoint |
| `OLLAMA_MODEL` | `llama3.2` | Model tag |
| `OXE_URL` | `http://127.0.0.1:4479` | Offline search cache |
| `BRUTE_GENIUS_MAX_COST` | `0.50` | Hard USD ceiling for plan() |
| `BRUTE_GENIUS_CHIP` | `cpu` | Accelerator type for cost model |
| `EXEC_SANDBOX_OFFLINE` | `0` | `1` = never fetch VM images at runtime |
| `MAX_PIPELINE_ITERS` | `25` | Safety stop |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## Repository layout

```
offline-pipeline-agent/
├── agent.py                 # Main pipeline agent
├── requirements.txt
├── README.md
├── LICENSE                  # MIT
├── brute_genius/            # Vendored exhaustive-search MCP server + client
│   ├── __init__.py
│   ├── client.py            # plan / launch / results / kill wrappers
│   ├── server.py
│   ├── enumerator.py
│   ├── objectives.py
│   ├── xpu.py
│   ├── provider.py
│   └── mock_provider.py
└── scripts/
    ├── setup.sh             # Online one-time install
    ├── ingest.sh            # Seed oxe cache from queries.txt
    ├── run_offline.sh       # Offline entry point
    └── queries.txt          # Search queries to cache while online
```

---

## Honest limitations

1. **oxe is a cache, not a crawl.** Only queries you ingested while online return results. New queries return `[]`.
2. **Brute Genius objectives are registry-only.** The server never executes caller-supplied code. Add domain objectives (Dice, control reward, …) inside `brute_genius/objectives.py`.
3. **Mock provider by default.** Real money is only spent when you swap `MockProvider` for a cloud provider (RunPod, etc.). The cost ceiling still applies.
4. **Training stub is illustrative.** Replace the sandbox code in `stage_training` with your real training loop; the isolation contract stays identical.
5. **KVM / HVF recommended.** Without hardware virtualisation QEMU falls back to TCG (10–50× slower).

---

## License

MIT — see [LICENSE](LICENSE).

Brute Genius components retain the original copyright notice from  
[ljrseals-dev/redesigned-fiesta](https://github.com/ljrseals-dev/redesigned-fiesta).

---

## Citation / methodology source

Stage definitions, quality gates and attribution routes follow the public methodology:

> AI 模型研发通用流水线 — [ai-pipeline2.html](https://aie.gitcc.com/aic/talk/ai-pipeline2.html)
