# Reproducing the 300-episode comparison

## Environment and data

Use Python 3.9 and a CUDA-capable PyTorch installation. The original runs used `trafficEnv39` with PyTorch 2.1.0 + CUDA 12.1, CityFlow 0.1 and one GPU per process. Put `data/raw_data` in place before running; see the Data section of `README.md`.

## Commands

Run from the repository root. For mydata4x4:

```bash
python run.py -a hamhppo300 -w cityflow -n cityflow_mydata4x4 \
  --prefix HAMH300_mydata_s1 --seed 1 --ngpu 0 --debug False

python run.py -a hamhppo_rec300 -w cityflow -n cityflow_mydata4x4 \
  --prefix HAMHREC300_mydata_s1 --seed 1 --ngpu 0 --debug False
```

Use the environment-specific alias/network pairs in the README for Jinan, Hangzhou, Manhattan and NewYork16. Each run uses 300 episodes and one seed; repeat seeds 1–3 for the reported mean ± sample standard deviation.

Example for Hangzhou (HAMHRec, seed 1):

```bash
python run.py -a hamhppo_rec300_hz -w cityflow -n cityflow_hamhppo_hz \
  --prefix HAMHREC300_hangzhou_s1 --seed 1 --ngpu 0 --debug False
```

## Reading results

Each run logs `Final Travel Time is ...` at the end and prints it after the 300th episode. The reported value is the final average travel time (ATT); lower is better. For each version and environment, average the seed-level final values and report sample standard deviation.

The final 300-episode, 3-seed values are:

| Environment | Original HAMH-PPO | HAMHRec |
|---|---:|---:|
| mydata4x4 | 399.40 ± 73.23 | 527.71 ± 53.45 |
| Jinan 3×4 | 407.43 ± 19.20 | 411.29 ± 34.50 |
| Hangzhou 4×4 | 326.96 ± 1.89 | 327.72 ± 2.49 |
| Manhattan 16×3 | 177.84 ± 0.70 | 178.57 ± 0.85 |
| NewYork16 | 635.90 ± 69.38 | 636.64 ± 21.35 |

## Caveats

- The original row uses the unmodified implementation; its recurrent hidden-state issue was intentionally not fixed.
- HAMHRec is a correctness baseline, not a performance improvement claim; the original is better on all five environments in this sample.
- Three seeds are descriptive; no significance claim is made.
- Evaluation samples from the policy rather than taking argmax, so a fresh eval-only run may differ from the training-time final value.
