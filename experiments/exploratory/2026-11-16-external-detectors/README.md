# External detector gates (exploratory, 2026-11-15/16)

Both FAIL; see docs/00-progress-and-index.md (2026-11-15 YASA stager gate, 2026-11-16 events gate).

- `yasa_extract.py`, `events_extract.py`: run with a separate venv (yasa 0.8.1, mne 1.13.2); they write
  `yasa_causal.npz` / `events_causal.npz` next to the script (not committed; regenerate).
- `yasa_gate.py`, `events_gate.py`: run from `2026-competition` with the main interpreter. The `SCR` path inside
  points at the original session scratchpad; change it to this folder to rerun.
- `events_gate.log`: output of the events gate.
