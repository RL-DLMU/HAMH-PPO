# HAMH-PPO and HAMHRec: the two versions in this package

## Original HAMH-PPO

HAMH-PPO (Zhou et al., *Using a single actor to output personalized policy for different intersections*, arXiv:2503.07678; Neural Networks, 2026) is a CTDE traffic-signal-control method. A shared actor reads local observation history and outputs both a phase-action distribution and a hyper-action weight vector. A centralized graph-attention critic produces K value heads. The hyper-action weights combine those heads into the scalar value used by PPO/GAE, so one shared actor can produce personalized value estimates for different intersections.

The original implementation in `agent/hamhppo.py` has a recurrent-state inconsistency. Behavior rollouts in `get_action()` use the carried GRU hidden state. PPO re-evaluation in `train()`, however, starts the actor from a zero hidden state, because `init_hidden()` returns `None`. The PPO ratio therefore compares probabilities from two different conditioning paths.

## HAMHRec

`agent/hamhppo_rec.py` defines `HAMHPPORec(HAMHPPO)`. It keeps the actor, the K critic heads, the hyper-action mechanism, the PPO objective and the training budget unchanged. It fixes only the hidden-state usage:

- each transition stores the behavior hidden state before the action, `h_in`, and after the action, `h_out`;
- current PPO log-probability, current actor weights and current value use `h_in`;
- next-state actor and the bootstrap target use `h_out`.

HAMHRec is a correctness baseline. It is not a new algorithm and it is not claimed to improve performance. In the 300-episode, three-seed comparison in this repository, the original buggy HAMH-PPO is better than HAMHRec on all five environments. That result means the bug can act like a form of noise or regularization in this setting; it does not justify retaining an inconsistent PPO estimator.

## Results

| Environment | Original HAMH-PPO (bug retained) | HAMHRec |
|---|---:|---:|
| mydata4x4 | 399.40 ± 73.23 | 527.71 ± 53.45 |
| Jinan 3×4 | 407.43 ± 19.20 | 411.29 ± 34.50 |
| Hangzhou 4×4 | 326.96 ± 1.89 | 327.72 ± 2.49 |
| Manhattan 16×3 | 177.84 ± 0.70 | 178.57 ± 0.85 |
| NewYork16 | 635.90 ± 69.38 | 636.64 ± 21.35 |

These are 300-episode, 3-seed final ATT means and sample standard deviations; lower is better.

## Code map

- `agent/hamhppo.py`: original HAMH-PPO; hidden-state issue intact.
- `agent/hamhppo_rec.py`: HAMHRec.
- `trainer/tsc_trainer.py`: environment loop, transition buffer and training; also checkpoints.
- `run.py`: entry point for training and `--eval_only`.
- `configs/tsc/`: original (`hamhppo*`) and corrected (`hamhppo_rec*`) configs.

## Research questions left open

The original and corrected versions differ only in hidden-state handling. Questions worth studying are: how large is the PPO gradient bias from zero-hidden re-evaluation; whether the effect is stable across more seeds and networks; whether the critic should also carry a recurrent state; and whether a sequence-level correction or burn-in is better than the minimal `h_in/h_out` replay. The important distinction is that correctness and performance are not the same claim.
