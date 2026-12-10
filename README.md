<h1 align="center">STIER</h1>

<p align="center">
  <strong>Stereo-Anchored, Identity-Aware Metric 4D Hand Egocentric Reconstruction for Robot Learning</strong>
</p>

<p align="center">
  Yuanfan Xu<sup>1,*</sup>, Zhehao Xu<sup>1,*</sup>, Shurui Zheng<sup>1,2</sup>,
  Chendianer Feng<sup>1,3</sup>, Jiesen Zhao<sup>1,4</sup>,
  Kunyang Lin<sup>1</sup>, Feng Gao<sup>1</sup>, Chao Yu<sup>2,†</sup>
</p>

<p align="center">
  <sup>1</sup> Striding AI · <sup>2</sup> Tsinghua University<br>
  <sup>3</sup> University of Science and Technology Beijing · <sup>4</sup> Beihang University<br>
  <sup>*</sup> Equal contribution · <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.07222"><img src="https://img.shields.io/badge/arXiv-2612.07222-b31b1b" alt="arXiv paper"></a>
  <a href="https://stier-ego.github.io/"><img src="https://img.shields.io/badge/Project-Page-2b7a78" alt="Project page"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/html/2612.07222v1#S0.F1">
    <img src="assets/stier-teaser.webp" alt="STIER paper Figure 1 showing wearer-hand selection, metric hand reconstruction, and benchmark comparisons" width="100%">
  </a>
</p>

<div align="center">
  <video src="https://github.com/user-attachments/assets/4b427789-2052-4491-a6cb-0a4ffa310e90" width="100%" controls></video>
</div>

## Method

STIER reconstructs the camera wearer's left and right hands from synchronized,
calibrated egocentric stereo video. It associates hand tracks across views
and uses stereo geometry to anchor hand scale and wrist position.

[![STIER paper Figure 2 showing hand association, stereo-anchored reconstruction, and motion refinement](assets/stier-overview.png)](https://arxiv.org/html/2612.07222v1#S3.F2)

## Quick start

Fill in [examples/sequence.json](examples/sequence.json) with your synchronized
stereo videos and camera calibration. Relative video paths are resolved from the
JSON file. Use metres for the camera-to-rig translations. After installation and
model setup, run from the repository root with a new output directory.

```sh
python demo.py --sequence examples/sequence.json --output runs/example
```

The demo writes `runs/example/reconstruction/predictions.json` with per-frame
MANO parameters and 21 joints per reconstructed hand. Joint coordinates are
in metres in the primary camera frame. Missing estimates are `null`.

## Installation

The demo runs on Linux with CUDA, BF16 support, and FFmpeg. From the repository
root, run the following in a Python 3.11 frontend environment with CUDA-enabled
PyTorch and torchvision.

```sh
python -m pip install -r requirements.txt \
  transformers==5.8.0 peft==0.21.2 accelerate==1.15.0 hydra-core==1.3.2
mkdir -p third_party
git clone https://github.com/yformer/EfficientTAM.git third_party/EfficientTAM
git -C third_party/EfficientTAM checkout abcd061ebd3cc6e7527d152d75b890126aaa53f6
```

`third_party/` holds local checkouts of the upstream repositories. Clone WiLoR
and HaWoR into `third_party/WiLoR` and `third_party/HaWoR` at the revisions below.
Install [SAM 3](https://github.com/facebookresearch/sam3#installation) in its own
environment with `setuptools==80.9.0` for its `pkg_resources` import.
Follow the WiLoR and HaWoR inference setup, then run this command in the
backend environment.

```sh
python -m pip install -r requirements.txt numpy==1.26.4 opencv-python==4.11.0.86
```

Set `frontend.sam_python` in the model manifest. Use `frontend.python` or
`backend.python` for stages that run in a separate environment from the demo.
HaWoR's SLAM and depth-estimation setup is optional.

For raw Fisheye624 video, see [camera setup](examples/fisheye624.md).

## Model files

Set the paths in [examples/models.json](examples/models.json) or pass your
own manifest with `--runtime`. Relative model paths are resolved from the manifest.

| Model | Source |
| --- | --- |
| SAM 3 | [Official gated checkpoint](https://huggingface.co/facebook/sam3) |
| Qwen3.5-9B | [Official base model](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) |
| STIER-Qwen | [Download v1.0.0](https://github.com/StridingAI/STIER/releases/download/stier-qwen-v1.0.0/STIER-Qwen.zip) (PEFT LoRA) |
| EfficientTAM-S | [Official model and weights](https://github.com/yformer/EfficientTAM#download-checkpoints) |
| WiLoR | [Source revision](https://github.com/rolpotamias/WiLoR/commit/fcb911312a38fa8badd30d9656a167485d61b8f9) · [Model downloads](https://github.com/rolpotamias/WiLoR) |
| HaWoR | [Source revision](https://github.com/ThunderVVV/HaWoR/commit/66c7d4108d58a716deccd192cb7645170cdc7bd7) · [Model downloads](https://github.com/ThunderVVV/HaWoR) |
| MANO | [Licensed model files](https://mano.is.tue.mpg.de/) |

Use `pretrained_models/model_config.yaml` from WiLoR and `hawor/model_config.yaml`
from the HaWoR model bundle. HaWoR requires both `hawor.ckpt` and `infiller.pt`.
Put `MANO_LEFT.pkl`, `MANO_RIGHT.pkl`, and
`mano_mean_params.npz` under `mano_root` and make them available to WiLoR in
its `mano_data/` directory.

## Citation

```bibtex
@misc{xu2026stierstereoanchoredidentityawaremetric,
  title={STIER: Stereo-Anchored, Identity-Aware Metric 4D Hand Egocentric Reconstruction for Robot Learning},
  author={Yuanfan Xu and Zhehao Xu and Shurui Zheng and Chendianer Feng and Jiesen Zhao and Kunyang Lin and Feng Gao and Chao Yu},
  year={2026},
  eprint={2612.07222},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.07222},
}
```

## License

The [Apache License 2.0](LICENSE) applies to the STIER source code. See the
upstream licenses for third-party software and checkpoints.
