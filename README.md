# RTOFT Code Release

This repository contains the code release for RTOFT, restarted tangent orthogonal finetuning. The current initial release includes the GLUE experiments with DeBERTaV3-base and the block parameterization (RTOFT-B). Additional experiment components may be added in future updates.

## Method

Between two restorations, the adapted weight is

    W (I + S),    S skew-symmetric and block diagonal,

so the forward pass needs one multiplication by S and builds no orthogonal matrix. The drift ||S||_2 is read after every optimizer step. When it reaches the tolerance tau, orthogonality is restored:

    W <- W polar(I + S),    S <- 0.

## Contents

- run_glue.py: GLUE training entry point.
- baselines/rtoft/: the tangent update, the drift trigger and the restoration.
- scripts/example_glue.sh: example GLUE launch command.
- requirements.txt: Python dependencies for the GLUE experiments.

## Environment

The code was tested with:

- Python 3.12
- PyTorch 2.2.0 + CUDA 11.8
- transformers 4.45.1
- datasets 4.5.0
- evaluate 0.4.6

For a fresh environment, install PyTorch for the target CUDA version first, then run:

    pip install -r requirements.txt

The model microsoft/deberta-v3-base and GLUE are downloaded from HuggingFace at the first run. To use a local cache, set HF_HOME.

## RTOFT options

| Flag | Default | Meaning |
|---|---:|---|
| --rtoft_tau | 0.10 | Tolerance of the drift trigger. Orthogonality is restored when the drift reaches it. 0 trains without restoration. |
| --rtoft_block_size | 32 | Block size b of S. It must divide the input dimension of every adapted layer. |

## GLUE setup

Shared settings: AdamW, weight decay 0, linear schedule with a warmup ratio of 0.1, classifier learning rate 5e-4, batch size 32, block size 32 and tau 0.10.

| Task | Learning rate | Epochs | Max seq. len. | Metric |
|---|---:|---:|---:|---|
| CoLA | 4e-4 | 20 | 64 | Matthews correlation |
| STS-B | 1e-3 | 20 | 128 | Pearson correlation |
| MRPC | 8e-4 | 30 | 256 | Accuracy |
| RTE | 5e-4 | 30 | 256 | Accuracy |
| SST-2 | 4e-4 | 10 | 128 | Accuracy |
| QNLI | 1e-4 | 5 | 256 | Accuracy |

The public validation set is split into two halves under the seed of the run. The first half selects the checkpoint, and the second half gives the reported score.

## Example

    bash scripts/example_glue.sh

For a short smoke test, add:

    --max_steps 20 --num_train_epochs 1 --evaluation_strategy no --save_strategy no --load_best_model_at_end False

Every restoration prints one line with its step and the drift that triggered it. A restoration changes W, so every checkpoint stores W and S in rtoft_state.pt.

## Notes

This is a compact initial RTOFT code release. Do not commit model weights, checkpoints, logs, HuggingFace caches, or experiment outputs.

## License

The RTOFT code in this repository is released under the Apache License 2.0 (see `LICENSE`). Third-party code keeps its original license; see `THIRD_PARTY_NOTICES.md`.

## Acknowledgements

The GLUE training script is modified from the HuggingFace Transformers example `run_glue.py` (Apache-2.0) via the PSOFT implementation (MIT, https://github.com/fei407/PSOFT). Their copyright and license notices are in `THIRD_PARTY_NOTICES.md`.
