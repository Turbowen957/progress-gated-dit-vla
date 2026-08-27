# 92% stage result: recorded protocol

This repository is a cleaned public reference implementation derived from the
project's stage code. The reported annual-review result is **92% mean success
rate** on the 10-task LIBERO-Long suite.

## Recorded evaluation protocol

- Benchmark: LIBERO-Long / `libero_10`
- Tasks: 10
- Episodes per task: 10
- Total rollouts per complete evaluation: 100
- Maximum environment steps per episode: 600
- Observation steps: 2
- Predicted action horizon: 16
- Executed action steps per policy query: 8
- Seed: 42

The historical run performed evaluation as a periodic rollout inside
`TrainDiffusionTransformerHybridWorkspace`: every 10 training epochs the
workspace called `LiberoRunner.run(policy)` and logged `test_mean_score`.
The W&B curve recorded a stage result of `test_mean_score = 0.92`.

The standalone `eval_libero_long.py` provided in this public release is a
convenience wrapper around the same `LiberoRunner`; it is not claimed to be the
original historical command.

## Historical training settings

- Epochs: 200
- Batch size: 256
- Rollout interval: 10 epochs
- Checkpoint interval: 10 epochs
- Validation interval: 10 epochs
- DDPM training steps: 100
- Diffusion inference steps: 100
- Transformer layers: 8
- Attention heads: 4
- Embedding dimension: 256
- Learning rate: 1e-4
- Optimizer betas: [0.9, 0.95]
- EMA: enabled

## Environment snapshot

The exact package snapshot exported from the historical run is preserved in
`requirements-locked-92pct.txt`.
