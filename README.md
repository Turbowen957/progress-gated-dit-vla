# Progress-Gated DiT-VLA

**Progress-Gated DiT-VLA for long-horizon robot manipulation** is the public
annual-review code release for the long-sequence VLA task of the project
“面向场景应用的具身智能关键技术研究”.

This repository is a cleaned reference implementation derived from the project's
stage code. It is based on the open-source Diffusion Policy framework and adds a
LIBERO-Long VLA execution pipeline.

## Main additions

- Two RGB views: global `agentview_rgb` and wrist `eye_in_hand_rgb`.
- Robot proprioception: end-effector position/orientation, joint state, and gripper state.
- Fixed 384-D task-language condition (`all-MiniLM-L6-v2`).
- A physical-progress gate computed from 5-D state:
  `ee_pos(3) + gripper_states(2) -> MLP(5,64,1) -> alpha_t`.
- Complementary visual fusion:
  `alpha_t * F_global` and `(1 - alpha_t) * F_wrist`.
- Language features are appended after visual gating and do not participate in
  the computation of `alpha_t` in this release.
- Conditional Diffusion Transformer action generation.
- 7-D relative actions: `[dx, dy, dz, drx, dry, drz, gripper]`.
- 16-step action prediction with 8-step receding-horizon execution.
- Zero-shift symmetric action normalization for relative actions.

## Stage result used in the annual review

The annual-review report uses the **92%** stage result on LIBERO-Long:

- 10 long-horizon tasks
- 10 closed-loop episodes per task
- 100 episodes per complete evaluation
- maximum 600 environment steps per episode
- mean success rate: **92%**

See `docs/experiment_92pct.md` for the recorded protocol. The original W&B run
performed evaluation through periodic `LiberoRunner.run(policy)` calls inside the
training workspace. The standalone evaluator in this repository was added for
convenient post-training testing and is not presented as the original historical
command.

## Repository layout

```text
diffusion_policy/                         upstream framework + project adaptations
  config/task/libero_long_10.yaml         LIBERO-Long task definition
  policy/diffusion_transformer_hybrid_image_policy.py
  env_runner/libero_runner.py
  dataset/robomimic_replay_image_dataset.py
  workspace/train_diffusion_transformer_hybrid_workspace.py
scripts/build_language_embeddings.py      build the 10x384 language dictionary
scripts/train_libero_long.sh               annual-review training entrypoint
scripts/eval_libero_long.sh                standalone evaluation helper
eval_libero_long.py                        checkpoint evaluator
docs/experiment_92pct.md                   recorded evaluation protocol
requirements-locked-92pct.txt              historical environment snapshot
```

## Data preparation

The LIBERO dataset and model checkpoints are not redistributed in this repository.
Prepare the merged 10-task HDF5 file and set:

```bash
export LIBERO_DATASET_PATH=/path/to/libero_10_merged.hdf5
```

Build language embeddings:

```bash
python scripts/build_language_embeddings.py \
  --model sentence-transformers/all-MiniLM-L6-v2 \
  --output libero_10_text_embs.pt

export LIBERO_TEXT_EMB_PATH=$PWD/libero_10_text_embs.pt
```

## Training

```bash
bash scripts/train_libero_long.sh
```

The public configuration records the annual-review protocol: seed 42, 200 epochs,
batch size 256, 10-episode-per-task rollout every 10 epochs, horizon 16, and 8
executed action steps.

## Standalone evaluation

Given a compatible checkpoint:

```bash
bash scripts/eval_libero_long.sh /path/to/model.ckpt eval_output
```

or:

```bash
python eval_libero_long.py \
  --checkpoint /path/to/model.ckpt \
  --output-dir eval_output \
  --episodes-per-task 10 \
  --max-steps 600 \
  --task-emb-path "$LIBERO_TEXT_EMB_PATH"
```

The evaluator writes `eval_log.json` and prints the mean success rate.

## Environment

The historical run used Python 3.9.23 and an NVIDIA RTX PRO 6000 Blackwell GPU.
Key recorded packages include PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128,
LIBERO 0.1.0, robosuite 1.4.1, robomimic 0.2.0, MuJoCo 3.3.7,
diffusers 0.11.1, and transformers 4.28.0.

See `requirements-locked-92pct.txt` for the full package snapshot.

## Upstream and license

This work is derived from the open-source Diffusion Policy project. The upstream
MIT license is retained. See `THIRD_PARTY_NOTICE.md` and `LICENSE` for details.
