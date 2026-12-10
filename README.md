# IBL Brainwide Foundation Model

See [project docs](https://docs.google.com/document/d/1lhhA07_1KWONB1AxTGaJpLKcnnxlwi5FfMsZNtONXLE/edit?usp=sharing).

A multimodal MAE transformer that predicts spikes per brain region. See [CLAUDE.md](CLAUDE.md) for the design.

## Installation

Python 3.11. For a specific CUDA build of torch, install it first:
```
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
pip install -e .
```

Then create a [Weights & Biases](https://wandb.ai) account and `wandb login`.


## Data

All artifacts live under one `data_path` (default `/work/hdd/bfsx/$USER/brainwide`).

#### 1. Neural

```
sbatch scripts/data/extract_neural_data.sh EID
```
Writes `<data_path>/neural/processed/{train,val,test}_<EID>.h5` and unions this session's surviving regions into `src/datasets/neural/regions.txt`.

#### 2. Video frames (for AE training)

```
sbatch scripts/data/extract_video_frames.sh EID
```
Downloads left + right mp4 + frame-times via ONE into `<data_path>/video/raw/` (alyx layout) and samples sparse PNGs into `<data_path>/video/processed/<EID>/<view>/`.

#### 3. Train the video autoencoder

```
sbatch scripts/data/train_video_autoencoder.sh EID
```
Default trains one shared AE across all views (`combined`). Pass `left`/`right` for a per-view AE.

#### 4. Extract + align video latents

```
sbatch scripts/data/extract_video_latents.sh EID
```
Runs the AE over each mp4, bin-aligns to the neural trial grid, and writes `<data_path>/video/latents/processed/<view>/{split}_<EID>.h5`. Trials outside the common video time range are dropped from the neural h5 (in place) so per-trial indexing stays aligned.


## Training

```
sbatch scripts/train.sh                                              # spikes-only
sbatch scripts/train.sh --input_mods CA1 CA3 DG --target_mods VISa   # leave-region-out
sbatch scripts/train.sh --mode encoding                              # all behaviors + videos -> spikes
```
`target_mods` must be brain-region names (or empty = all active regions). Anything else is forwarded as a Hydra override.


## Inference

```
sbatch scripts/inference/eval.sh --checkpoint_path CKPT_PATH
```
Same flag set as `train.sh`.
