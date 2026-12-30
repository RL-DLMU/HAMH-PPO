# Validation notes

## Syntax and repository checks

```text
python scripts/check_repo.py
checked 33 Python files
OK
```

`python run.py -h` imports the agent registry and prints command-line help, confirming that the code and registry load in the test environment.

## Training and checkpoint round-trip

The HAMHRec smoke config (`hamhppo_rec_smoke`) uses 2 episodes on mydata4x4.

| Method | smoke config | training final ATT | saved checkpoint | eval-only ATT |
|---|---|---:|---|---:|
| HAMHRec | `hamhppo_rec_smoke` | 1006.7543 | `model/2_0.pt` (702,544 bytes) | 1106.6351 |

Commands:

```bash
python run.py -a hamhppo_rec_smoke -w cityflow -n cityflow_mydata4x4 \
  --prefix SMOKE_HAMHREC --seed 1 --thread_num 1 --ngpu 0 --debug False
python run.py -a hamhppo_rec_smoke -w cityflow -n cityflow_mydata4x4 \
  --prefix SMOKE_HAMHREC_EVAL --seed 1 --thread_num 1 --ngpu 0 --debug False \
  --eval_only --checkpoint <path-to-model/2_0.pt>
```

After sanitizing replay paths in `configs/sim/`, the same 2-episode training was rerun with `SMOKE2_HAMHREC` and saved `2_0.pt`; the final value matched (1006.7543 / 1066.4464 test). This confirms that training still works with replay outputs disabled.

The different test-time ATT after reloading is expected: original HAMH `get_action()` samples from the policy rather than taking argmax, and the RNG state differs between the training-time final test and a fresh evaluation process.

## Pretrained HAMHRec checkpoints

All three HAMHRec seed-1 checkpoints in `models/` were loaded with `--eval_only --checkpoint` and completed a full evaluation. Values are recorded in the pretrained table of `README.md`. After sanitizing the config replay paths, the Hangzhou HAMHRec checkpoint was evaluated again and returned ATT 330.5957, confirming the sanitized config still works.

## Original HAMH-PPO

The original HAMH-PPO 300-episode, 3-seed runs completed normally (15 runs, 5 environments); their final values are in `results/hamh_original_300.csv`. The original trainer's `save_model` call is commented out, so those original runs did not leave model states; the original code is tested by completed training runs, not by a released original checkpoint.


