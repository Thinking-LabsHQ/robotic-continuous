# robotic-continuous

The perpetual learning loop: continuous memory consolidation running inside the
model's own lifecycle. Facts written during conversation are verified, consolidated
and re-calibrated without human intervention.

## The operating cycle

```mermaid
flowchart TD
    subgraph live operation
        C[conversation] -->|fact stated| W[write into weights]
        W --> V[verify recall]
    end
    subgraph idle consolidation
        I[idle detected] --> R[replay recent writes]
        R --> S[sparsify + renormalize]
        S --> X[re-verify full ledger]
        X -->|degraded memory| FIX[repair write]
        FIX --> X
    end
    V --> I
    X --> C
```

## Why continuous

A single write is a fast, noisy event — the hippocampal stage. Durable memory in
the brain is the product of consolidation: replay, sparsification, integration.
This daemon implements that second stage for the weight-space memory system:
during idle cycles it re-verifies every fact in the ledger, consolidates writes
that were left in fast-write state, and repairs any memory that verification shows
degraded. The model's memory is maintained as a living structure, not written once
and abandoned.

## Contents

| File | Role |
|---|---|
| `daemon.py` | continuous-learning daemon: write-verify-consolidate cycle orchestration |
| `livedaemon.py` | live-chat integration: writes triggered during serving |
| `consolidate.py` | consolidation passes over the ledger |

Companion repositories: the write machinery in visitor-runtime, calibration
tooling in robotic-memory-tools.

## Usage

`livedaemon.py` is the production daemon — it owns the model server lifecycle
(write, reload, verify, consolidate) and runs continuously:

```
python3 livedaemon.py [port] [interval_seconds] [model.gguf]
```

`daemon.py` is the lighter retrieval-practice driver for an already-running
server; `consolidate.py` holds the shared consolidation logic both use.
Everything is logged as JSONL for later analysis.

## License

MIT. Built by ThinkingLabs.
