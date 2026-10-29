# SO-NNN — short title

**Status:** planned | running | completed | failed | abandoned
**Date:** YYYY-MM-DD
**Decision:** (fill in after results)

## Question and hypothesis

What do we want to learn? What do we expect, and why?

## Control and single change

What is the comparison run? Exactly one thing differs from it (or state the
pre-planned paired comparison).

## Setup

| Item | Value |
|---|---|
| Task | `eeg _sleep_onset_stream` |
| Dataset / split | |
| Model | |
| Seed(s) | |
| Key config overrides | |
| Command / script | |
| Organizer repo commit | `2b53aec91c111f8b5423b6674f096c48cc1a99af` |
| Script (frozen once reported) | `scripts/experiments/soNNN_name.py` |
| Our repo commit | (from `provenance.json`; scripts must match this commit) |
| Provenance file | `experiments/results/SO-NNN/provenance.json` |
| NeuralBench / torch | 0.4.0 / 2.14.1+cu126 |
| Hardware | RTX 4060 Ti 16 GB, N_CPUS = 2 |
| Results dir | |

## Decision rule (written before running)

e.g. "Promote if val W-bMAE improves ≥ X s over the control across 3 seeds."

## Results

| Metric | Value |
|---|---:|
| `val/wbmae_stream_mean` | |
| `test/wbmae_stream_mean` | |
| unweighted bMAE / plain MAE | |
| wall-clock / peak GPU / peak RAM | |

Per-bin and per-recording observations:

## Interpretation

What happened, what it means, what surprised us.

## Next step

## Artifacts

Checkpoint path, resolved config path, any exported submission folder.
