<div align="center">

# SNR-Edit: Structure-Aware Noise Rectification for Inversion-Free Flow-Based Editing

<div>
  <strong>Lifan Jiang</strong> &nbsp;
  <strong>Boxi Wu</strong> &nbsp;
  <strong>Yuhang Pei</strong> &nbsp;
  <strong>Tianrun Wu</strong> &nbsp;
  <br>
  <strong>Yongyuan Chen</strong> &nbsp;
  <strong>Yan Zhao</strong> &nbsp;
  <strong>Shiyu Yu</strong> &nbsp;
  <strong>Deng Cai</strong>
</div>

<div>
  State Key Lab of CAD&CG, Zhejiang University
</div>

<div>
  <em>Accepted by ACM MM 2026</em>
</div>

<br>

<p>
  <a href="https://arxiv.org/abs/2601.19180">
    <img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?style=flat&logo=arxiv&logoColor=white" alt="Paper">
  </a>
  &nbsp;&nbsp;
  <a href="http://47.94.209.197:5008/">
    <img src="https://img.shields.io/badge/Project-Page-20BEFF?style=flat&logo=google-chrome&logoColor=white" alt="Project Page">
  </a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/datasets/qingjiu151/SNR-Bench">
    <img src="https://img.shields.io/badge/Dataset-HuggingFace-111111?style=flat&logo=huggingface&logoColor=FFD21E" alt="Dataset">
  </a>
</p>

</div>

---

## Overview

SNR-Edit is a training-free image editing method built on
[FlowEdit](https://github.com/fallenshock/FlowEdit). It rectifies the source trajectory
noise with segmentation-derived structural guidance, reducing trajectory drift and
improving structural preservation during source-to-target editing. This repository
provides minimal single-image inference for Stable Diffusion 3 Medium and FLUX.1-dev.

## Installation

The code is intended for Linux, Python 3.10, and an NVIDIA GPU. The FlowEdit sampling
code depends on several Diffusers internals, so `diffusers==0.30.1` is pinned. The
commands below use the CUDA 12.4 PyTorch wheels; choose the matching command from the
[PyTorch installer](https://pytorch.org/get-started/locally/) if the system uses a
different CUDA runtime.

```bash
conda create -n spe-flowedit python=3.10 -y
conda activate spe-flowedit

pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### SAM2

Structure-aware noise rectification uses the official
[SAM2](https://github.com/facebookresearch/sam2) implementation:

```bash
git clone https://github.com/facebookresearch/sam2.git third_party/sam2
pip install -e third_party/sam2
```

SAM2 may try to compile an optional CUDA extension. If a matching CUDA toolkit is not
available, installation can be performed without that extension:

```bash
SAM2_BUILD_CUDA=0 pip install -e third_party/sam2
```

### OpenAI CLIP (optional evaluation dependency)

CLIP is not required by `run_single_image.py`. Install the official
[OpenAI CLIP](https://github.com/openai/CLIP) package only when computing CLIP-based
evaluation metrics:

```bash
pip install ftfy regex
pip install git+https://github.com/openai/CLIP.git
```

Do not use `pip install clip`; the package with that PyPI name is not the OpenAI CLIP
implementation expected by the evaluation code. CLIP model weights, such as `ViT-B/32`,
are downloaded automatically the first time `clip.load()` is called.

## Model weights

Both diffusion checkpoints are gated on Hugging Face. Open the model pages, sign in,
and accept their terms before downloading:

- [Stable Diffusion 3 Medium Diffusers](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers)
- [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)

Then authenticate and download the repositories to local directories:

```bash
hf auth login
mkdir -p checkpoints

hf download stabilityai/stable-diffusion-3-medium-diffusers \
  --local-dir checkpoints/stable-diffusion-3-medium-diffusers

hf download black-forest-labs/FLUX.1-dev \
  --local-dir checkpoints/FLUX.1-dev
```

SNR-Edit uses the original SAM2 Hiera-L checkpoint. Download it as follows:

```bash
wget -P checkpoints \
  https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
```

Its matching config is included by the installed SAM2 package and is selected with
`configs/sam2/sam2_hiera_l.yaml`. No separately trained SPE checkpoint is required.

## Single-image inference

The source prompt should describe the input image accurately. The target prompt should
describe the complete desired image, rather than only the edit instruction. Input images
are converted to RGB, resized so the longest side is at most 1024 pixels, and cropped to
a model-compatible size (multiples of 16 for SD3 and 32 for FLUX).

### Stable Diffusion 3 with SPE

```bash
CUDA_VISIBLE_DEVICES=0 python run_single_image.py \
  --model_type SD3 \
  --model_path checkpoints/stable-diffusion-3-medium-diffusers \
  --input_image path/to/source.jpg \
  --source_prompt "a silver car parked on a city street" \
  --target_prompt "a red car parked on a city street" \
  --output_path outputs/sd3_spe.png \
  --use_spe \
  --sam2_checkpoint checkpoints/sam2_hiera_large.pt \
  --spe_map_path outputs/source_spe.npy \
  --local_files_only
```

### FLUX.1-dev with SPE

```bash
CUDA_VISIBLE_DEVICES=0 python run_single_image.py \
  --model_type FLUX \
  --model_path checkpoints/FLUX.1-dev \
  --input_image path/to/source.jpg \
  --source_prompt "a silver car parked on a city street" \
  --target_prompt "a red car parked on a city street" \
  --output_path outputs/flux_spe.png \
  --use_spe \
  --sam2_checkpoint checkpoints/sam2_hiera_large.pt \
  --spe_map_path outputs/source_spe.npy \
  --local_files_only
```

When `--spe_map_path` already exists, it is loaded directly and SAM2 is not initialized.
When it does not exist, the script generates the map and saves it at that path. This is
useful for reusing one segmentation across multiple prompts or models. To reduce GPU
memory pressure during extraction, add `--spe_device cpu`; this is slower but keeps SAM2
off the GPU. The map path must end in `.npy`.

If `--model_path` is omitted, the script uses the corresponding Hugging Face model ID and
lets Diffusers use its normal cache. Omit `--local_files_only` in that case.

## Default inference settings

| Setting | SD3 | FLUX |
| --- | ---: | ---: |
| `T_steps` | 50 | 28 |
| `n_avg` | 1 | 1 |
| `src_guidance_scale` | 3.5 | 1.5 |
| `tar_guidance_scale` | 13.5 | 5.5 |
| `n_min` | 0 | 0 |
| `n_max` | 33 | 24 |
| `seed` | 42 | 10 |
| `spe_noise_scale` | 0.9 | 0.9 |
| `spe_scale` | 0.1 | 0.1 |

Every value can be overridden on the command line. Run
`python run_single_image.py --help` for the full option list. FP16 is used by default to
run inference; `--dtype bfloat16` is also available on supported GPUs.

## 📌 Citation

If you find our work helpful, please consider citing:

```bibtex
@misc{jiang2026snreditstructureawarenoiserectification,
  title={SNR-Edit: Structure-Aware Noise Rectification for Inversion-Free Flow-Based Editing},
  author={Lifan Jiang and Boxi Wu and Yuhang Pei and Tianrun Wu and Yongyuan Chen and Yan Zhao and Shiyu Yu and Deng Cai},
  year={2026},
  eprint={2601.19180},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2601.19180}
}
```

## Acknowledgements

The editing sampler is based on the official
[FlowEdit implementation](https://github.com/fallenshock/FlowEdit). SPE mask extraction
uses [SAM2](https://github.com/facebookresearch/sam2). Please retain upstream notices and
cite FlowEdit when using this code:

```bibtex
@inproceedings{kulikov2025flowedit,
  title={FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models},
  author={Kulikov, Vladimir and Kleiner, Matan and Huberman-Spiegelglas, Inbar and Michaeli, Tomer},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={19721--19730},
  year={2025}
}
```
