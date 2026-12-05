# Perturbing the Path: Hard-Clock Flow Matching as a Limited-Data Regularizer

PyTorch implementation of **Hard-Clock Flow Matching** for unconditional image generation at 256 × 256 resolution.

Hard-Clock Flow Matching assigns each spatial latent location a random unlock time during training. The location stays at its data value until it unlocks, then moves linearly toward its Gaussian noise endpoint. The velocity network sees the intermediate state and global time, with the unlock times kept hidden. The method retains the standard flow-matching loss, DiT backbone, and ODE sampler.

## Results

**Unconditional image generation at 256 × 256.** The values below are from Table 1 of the paper. FID and recall are computed from 50,000 generated images per model against the full-data reference. Bold marks the better result in each pair. The AFHQv2 rows use the full training split of each domain.

| Dataset | Training images | Base FM FID ↓ | Hard-Clock FM FID ↓ | Base FM recall ↑ | Hard-Clock FM recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFHQ | 5,000 | 18.06 | **12.79** | 0.236 | **0.307** |
| CelebA-HQ | 5,000 | 17.50 | **10.42** | 0.153 | **0.281** |
| LSUN-Church | 5,000 | 18.34 | **14.27** | 0.199 | **0.264** |
| AFHQ-Cat | 5,065 | 7.94 | **6.28** | 0.198 | **0.276** |
| AFHQ-Dog | 4,678 | 12.95 | **11.89** | 0.397 | **0.506** |
| AFHQ-Wild | 4,593 | 4.80 | **4.07** | 0.170 | **0.230** |
| FFHQ (full) | 63,000 | **4.80** | 5.67 | **0.508** | 0.484 |
| CelebA-HQ (full) | 30,000 | 5.27 | **4.91** | 0.423 | **0.439** |
| LSUN-Church (full) | 126,227 | **5.17** | 6.37 | **0.509** | 0.469 |

Hard-Clock FM improves both metrics in all six limited-data settings in Table 1. In the nested sweeps (Figure 2), Base FM regains the FID lead between 10k and 14k on FFHQ and between 5k and 10k on LSUN-Church. Hard-Clock FM leads on both metrics from 5k through 30k on CelebA-HQ.

At CelebA-HQ 2.5k, 19.84% of Base FM generations and 0.06% of Hard-Clock FM generations fall below the nearest-training-image LPIPS threshold of 0.2 (Figure 3). At that size, Base FM has lower FID and Hard-Clock FM has higher recall.

## Installation

Use a Linux environment with CUDA-enabled PyTorch and a matching TorchVision build. The training example below uses four GPUs.

```bash
git clone https://github.com/hytae1993/Perturbing-the-Path-Hard-Clock-Flow-Matching-as-a-Limited-Data-Regularizer.git
cd Perturbing-the-Path-Hard-Clock-Flow-Matching-as-a-Limited-Data-Regularizer
python -m pip install accelerate diffusers torchdiffeq timm einops numpy scipy Pillow tqdm matplotlib
```

The latent extractor and sampler load the frozen `stabilityai/sd-vae-ft-mse` VAE from Hugging Face. The first run may need to download the model weights.

## Datasets

Prepare image folders for FFHQ, CelebA-HQ, LSUN-Church, or the individual AFHQv2 domains. The extractor accepts standard image files in nested directories. If your data are in LMDB or TFRecord format, export the relevant split as images first.

- **FFHQ** follows the fixed 63,000/7,000 train/validation split used by [Latent Flow Matching](https://github.com/VinAIResearch/LFM). See the [NVAE FFHQ preparation instructions](https://github.com/NVlabs/NVAE#set-up-file-paths-and-data) for the split. Extract latents from the training images.
- **CelebA-HQ and LSUN-Church** use fixed nested subsets from their respective training sets. Use the same full latent cache and subset seed for both methods.
- **AFHQv2** uses the full training split for each domain separately (Cat, Dog, and Wild).

## Reproduce CelebA-HQ 5k

Run the following commands from the repository root. Set `CELEBA_HQ` to the full 30,000-image CelebA-HQ folder. Both training runs use the same 5,000 images. Evaluation uses the full CelebA-HQ reference.

### 1. Prepare latents and reference statistics

```bash
CELEBA_HQ=/path/to/celeba_hq

python -m hard_clock_flow_matching.extract_latents \
  --dataset celeba_hq --datadir "$CELEBA_HQ" --image_size 256 \
  --save_dir data/latents --save_flipped --store_std

python -m hard_clock_flow_matching.pytorch_fid.compute_stat_from_folder \
  --datadir "$CELEBA_HQ" --image_size 256 \
  --save_path data/stats/celebahq_stat.npy
```

### 2. Train both models

```bash
for algo in fm async; do
  accelerate launch --multi_gpu --num_processes 4 --module vanila_lfm.train_flow_latent \
    --algo "$algo" --dataset_name celeba_hq_n5000 \
    --latents_path data/latents/celeba_hq_latents.pt --subset_size 5000 --subset_seed 42 \
    --model_type DiT-L/2 --image_size 256 --batch_size 8 \
    --lr 2e-4 --no_lr_decay --seed 42 --ckpt_every 10000 \
    --fid_every 10000 --fid_num_samples 5000 --fid_seed 42 \
    --fid_stat_path data/stats/celebahq_stat.npy
done
```

`fm` selects Base FM and `async` selects Hard-Clock FM with the paper's default clock parameters. Both runs use DiT-L/2, an effective batch size of 32, and AdamW with a constant learning rate of `2e-4`. The trainer logs FID on 5,000 samples every 10,000 updates in `results/celeba_hq_n5000/<algo>/fid_log.csv`.

### 3. Sample and evaluate

For each method, choose the checkpoint with the lowest observed proxy FID from its log. Set `CHECKPOINT` to that file and use a separate output directory for each method. The example below evaluates Hard-Clock FM using 50,000 generated images, adaptive Dopri5 sampling, and VGG-16 recall with `k=3`.

```bash
CHECKPOINT=/path/to/ckpt_stepXXXXXXX.pt
EVAL_DIR=results/celeba_hq_n5000/async/eval

python -m hard_clock_flow_matching.sample \
  --checkpoint "$CHECKPOINT" --output_dir "$EVAL_DIR/samples" \
  --num_samples 50000 --method dopri5 --atol 1e-5 --rtol 1e-5 --seed 42

python -m hard_clock_flow_matching.pytorch_fid.metrics \
  --fake_path "$EVAL_DIR/samples" --num_fake 50000 \
  --real_path "$CELEBA_HQ" --precomputed_stats data/stats/celebahq_stat.npy \
  --compute_recall 1 --recall_feat_net vgg --recall_k 3 --recall_resize 256 \
  --pr_no_equalize --save_json "$EVAL_DIR/metrics.json"
```

## Code map

| File or directory | Purpose |
| --- | --- |
| [`hard_clock_flow_matching/flow_path.py`](hard_clock_flow_matching/flow_path.py) | Base FM, hard-clock paths, and mean-schedule control |
| [`vanila_lfm/train_flow_latent.py`](vanila_lfm/train_flow_latent.py) | Latent flow-matching trainer |
| [`hard_clock_flow_matching/sample.py`](hard_clock_flow_matching/sample.py) | ODE sampling and VAE decoding |
| [`hard_clock_flow_matching/pytorch_fid/metrics.py`](hard_clock_flow_matching/pytorch_fid/metrics.py) | FID and recall evaluation |

<!-- Add the public paper URL and final BibTeX here once available. -->

## Acknowledgments

The latent flow-matching pipeline builds on [Latent Flow Matching](https://github.com/VinAIResearch/LFM), and the velocity backbone is adapted from [DiT](https://github.com/facebookresearch/DiT). The FFHQ split follows [NVAE](https://github.com/NVlabs/NVAE).

See the notices in the source files for license information.
