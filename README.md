# diffusion-inpainting: sketch-guided inpainting with spatial FiLM vs ControlNet on frozen SD1.5-inpainting

Can a ~1M-parameter spatial FiLM adapter add sketch control to a frozen SD1.5 inpainting UNet without hurting ordinary inpainting, and how close does it get to a ControlNet trained on the same data?

| File | |
| --- | --- |
| [adapters.py](adapters.py) | The framework: FiLM and ControlNet adapters, condition builders, one prediction call for every arm |
| [test_adapters.py](test_adapters.py), [test_pipelines.py](test_pipelines.py), [tiny.py](tiny.py) | CPU tests on a tiny random SD1.5-inpainting-shaped pipeline (no download) |
| [docs/GUIDE.md](docs/GUIDE.md) | How to build data, training and evaluation on top |
| [docs/Reduced_Project_Plan_SpatialFiLM.md](docs/Reduced_Project_Plan_SpatialFiLM.md), [docs/Proposal_DU2-1.pdf](docs/Proposal_DU2-1.pdf) | Design and proposal |

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt && pytest -q        # 39 passed, CPU
```

## API

| Name | Does |
| --- | --- |
| `film_cond(sketch, mask, present)` | `[B,1,H,W]` sketch, mask in [0,1], `[B]` bool → `[B,66,H/8,W/8]`: PixelUnshuffle(8) sketch, mask fraction, present flag |
| `controlnet_cond(sketch, mask, present)` | Same inputs → `[B,3,H,W]` |
| `SpatialFiLM(unet, targets=...)` | `y = x·(1+s·γ) + s·β` on GroupNorm outputs, zero-init (identity). `TARGETS`: 5 norms ≤32×32, 1.06M params. `TARGETS_64`: +2 norms at 64×64, 1.31M, **use this**. `attach`/`detach`, `.cond`, `.scale`; `state_dict()` is the adapter only; `from_state_dict(unet, sd)` loads |
| `controlnet_from(unet)` | ControlNet copy of the encoder, `conv_in` cut to `z_t`, 3-channel condition, 361M params |
| `predict_noise(unet, adapter, x9, t, text, sketch, mask, present, scale)` | One UNet call for R0 (`adapter=None`), FiLM or ControlNet. Use it everywhere so the arms differ only in the adapter |

Both adapters also work inside `StableDiffusionInpaintPipeline` / `StableDiffusionControlNetInpaintPipeline` (see `test_pipelines.py`).

## Results (proof of concept)

10k steps, 500 COCO val images, differences against the frozen model (R0). Adherence = correlation of the output's edges with the input sketch, in the mask.

| Adapter | Params | Adherence gain (PiDiNet) | vs ControlNet | Adherence gain (Canny) | LPIPS in mask, no sketch | FID, sketch / no sketch | Local CLIP gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FiLM, `TARGETS` | 1.06M | +0.167 | 45% | +0.070 | +0.001 | 36.1 / 38.6 | +0.46 |
| FiLM, `TARGETS_64` | 1.31M | +0.283 | 76% | +0.131 | −0.001 | 35.1 / 38.8 | +0.38 |
| ControlNet | 361M | +0.373 | 100% | +0.154 | −0.009 | 31.0 / 39.2 | +0.43 |

R0: FID 38.3 (N = 500, biased: compare arms only), local CLIP 19.0. A second edge extractor (Canny) gives the same ranking. Without a sketch no metric moves from R0, so no adapter harms inpainting; KID shows no difference at all. With a sketch, LPIPS and FID move towards the original partly because the sketch is taken from it. FiLM stays below the pre-registered 80% bar, so it does not match ControlNet.

Local CLIP differences between adapters are not significant (paired 95% intervals include 0). If the small lead of the weaker adapters is real, a likely reason: a model that follows the sketch less is freer to draw a typical-looking object, which CLIP recognises more easily.

## Decisions (from experiments)

| Decision | Evidence |
| --- | --- |
| Use `TARGETS_64` | +0.283 vs +0.167 adherence gain at 10k |
| lr: FiLM 5e-4, ControlNet 1e-4 | ControlNet diverges at 5e-4; FiLM improves up to 5e-4 (top of grid, higher untested) |
| Choose lr on sampled outputs, not loss | Loss noise ≈ differences between rates |
| Primary metric: sketch adherence (PiDiNet edges of output vs input sketch, in mask, gain over R0) | In-mask PSNR and KID separate no arm from R0; a Canny extractor ranks the arms the same |
| Fix the decision rule before evaluating: ≥80% of ControlNet's gain, LPIPS harm ≤0.02 | Rule committed before any checkpoint existed |
| Evaluate at 10k, report 5k and 20k | FiLM-64 levels off after 5k (leads ControlNet there); ControlNet still climbs at 20k |
| Keep 10% empty prompts, 10% dropped sketches | Sketch control identical with and without a prompt |
| PiDiNet sketches only | On Canny sketches every adapter is weaker, FiLM most |

## Pitfalls

Silent (wrong results, no error):

- Run PiDiNet on the **unmasked** image, then multiply by the mask.
- Crop image, sketch and panoptic map with the **same box**; panoptic with nearest interpolation.
- Build the 9-channel input like the pipeline: masked image = `image * (mask < 0.5)`, latent mask = nearest resize.
- Evaluation: same sampler, seed and noise for every arm; sketch goes to **both** CFG halves.
- Seed each evaluation item from its image id, so every run gets the same masks.
- Refuse evaluation images that are in `train_ids.json`.

Loud (cost time):

- torch must match the machine's CUDA (cu128: `torch==2.11.0`).
- `controlnet_aux` installs a CUDA 13 torchvision: reinstall `torchvision==0.26.0` from the cu128 index.
- SD1.5-inpainting download: ~5 GB; set `HF_HOME` to a disk with room.
- PiDiNet on train2017 takes ~2.5 h per process: shard, skip existing files, check every PNG opens.
- Evaluation of 500 items (R0 + 2 adapters × sketch / no sketch): ~2.5 h on a free A40, ~1.5 GB of PNGs.
- Shared server: pin `CUDA_VISIBLE_DEVICES`, start long jobs with `setsid nohup`, watch disk space; `rsync` to the NAS needs `--no-g --no-o`.
