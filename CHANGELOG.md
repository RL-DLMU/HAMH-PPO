# Changelog

## 2026-12-30 鈥?clean HAMH-PPO package

- Reorganized the repository into a clean HAMH-only code package containing exactly two method versions: original HAMH-PPO (`agent/hamhppo.py`) and corrected HAMHRec (`agent/hamhppo_rec.py`).
- Removed non-HAMH experimental variants and distributional prototypes, their configs, models and documentation.
- Kept the original HAMH-PPO implementation's recurrent hidden-state behavior intact for transparent baseline reproduction.
- Added the corrected recurrent replay variant **HAMHRec** (`agent/hamhppo_rec.py`): stores `h_in` and `h_out`, uses `h_in` for current PPO re-evaluation and `h_out` for next-state actor/target.
- Added environment-specific 300-episode configs and aliases for all five environments, including `_hz`, `_m16`, `_ny16` variants.
- Added `--eval_only --checkpoint` to `run.py` and actor/critic checkpoint helpers to `HAMHPPO`; training now saves checkpoints every 20 episodes and at the end.
- Added seed-1 300-episode pretrained HAMHRec checkpoints for mydata4x4, Jinan 3脳4 and Hangzhou 4脳4 under `models/`, with the README pretrained section and `models/SHA256SUMS`.
- Sanitized run-specific replay paths in `configs/sim/*.cfg` (replay output disabled by default) so training/evaluation does not modify tracked config files.
- Recorded the original HAMH-PPO and HAMHRec 300-episode results. Original buggy HAMH-PPO is better than HAMHRec on all five environments in this run; the hidden-state fix is a correctness change, not a performance improvement claim.

