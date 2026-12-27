# robotic-continuous

The perpetual learning loop: continuous memory consolidation running inside the
model's own lifecycle. Facts written during conversation are verified, consolidated
and re-calibrated during idle cycles — no human in the loop.

## Contents

- `daemon.py` — the continuous-learning daemon: orchestrates write-verify-consolidate
  cycles across the model's memory regions
- `livedaemon.py` — live-chat integration: writes triggered during serving
- `consolidate.py` — consolidation passes over the ledger

## License

MIT. Built by ThinkingLabs.
