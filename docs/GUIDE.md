# Guide: data, training, evaluation

Build each step on top of `adapters.py`. Numbers are from our run on one A40. Decisions and pitfalls: [README](../README.md).

Rules: minimal code; validate shapes and dtypes; test any branching logic on CPU with `tiny.py` first; call the UNet only through `predict_noise`; change one thing per experiment and fix its decision rule before looking at results.

Extra packages: `controlnet_aux==0.0.10` (step 2), `lpips==0.1.4` (step 4), optionally `torchmetrics[image]==1.9.0` (KID).

## 1 · R0 smoke test

`StableDiffusionInpaintPipeline` from `sd-legacy/stable-diffusion-inpainting` (fp16), one 512² photo, centred rectangle mask (white = repaint), noun prompt, seed 0. Print UNet params and the channels of `SpatialFiLM.TARGETS_64`.

Done: plausible fill; 859,535,364 params; channels 320/640/1280/2560/1920 + 320/960.

## 2 · Data

**COCO 2017:** `train2017.zip`, `val2017.zip`, `panoptic_annotations_trainval2017.zip` from `images.cocodataset.org` (≈21 GB zipped, ≈21 GB unpacked; unzip the inner panoptic zips too). 118,287 train / 5,000 val.

**Sketches (precompute once):**
```python
det = PidiNetDetector.from_pretrained("lllyasviel/Annotators").to("cuda")
e = det(img, detect_resolution=512, image_resolution=512, safe=False)
e.convert("L").resize(img.size, Image.BILINEAR).save(f"{out}/{stem}.png")
```
≈13 img/s per process; ≈10 GB for train.

**Dataset item:** `image [3,512,512]` in [-1,1], `mask [1,512,512]` in {0,1} (1 = repaint), `sketch [1,512,512]` in [0,1] already × mask, `present` bool, `prompt` str, `image_id`.

- Crop: shorter side → 512; random crop (train), centre crop (eval).
- Mask, 50/50: a COCO thing instance covering 1–50% of the crop, dilated 0–3% of the side; or 1–4 brush polylines, width 4–12% of the side.
- Sketch: soft PiDiNet; in training thresholded at 0.5 half the time; eval keeps it soft.
- Prompt: panoptic category covering most of the mask if coverage ≥ 0.4, else `object`; strip `-merged`/`-other`/`-stuff`, `-` → space.
- Training dropout, independent: 10% sketch (`present=False`, sketch zeroed), 10% empty prompt.

Done: sample grids look right; ≈18% of val items are labelled `object`.

## 3 · Training

- Frozen tokenizer, text encoder, VAE, UNet (assert `in_channels == 9`), `DDPMScheduler`; bf16 on GPU. Adapter only in AdamW, grad clip 1.0, batch 8.
- Per batch: `z0 = vae.encode(image)·sf`, `masked = vae.encode(image·(mask<0.5))·sf`, latent mask = nearest resize; noise `z0` at uniform random `t`; `x9 = cat(z_t, mask_lat, masked)`.
- `loss = mse(predict_noise(unet, adapter, x9, t, text, sketch, mask, present), noise)`.
- Save adapter-only checkpoints, `config.json` (args + git commit), `train_ids.json`, `log.jsonl`. Refuse a non-empty output folder.

**Overfit one fixed batch (noise and `t` fixed too), 1000 steps:** FiLM lr 1e-3: 0.0140 → 0.00039; ControlNet lr 1e-5: 0.0205 → 0.0020.

**Sweep** lr ∈ {1e-5, 1e-4, 5e-4}, 2000 steps, choose on sampled outputs. **Main runs:** 20k steps, checkpoint every 5k.

| | Peak memory (batch 8) | Speed, GPU to itself | Checkpoint |
| --- | --- | --- | --- |
| FiLM-64 | 10.4 GiB | 0.82 s/step | 5 MB |
| ControlNet | 17.4 GiB | ≈1.3 s/step | 1.4 GB |

## 4 · Evaluation

- First 500 val items, centre crop, soft sketches, noun prompts.
- One sampling loop for all arms: DDIM 50 steps, CFG 7.5 (empty-prompt unconditional half), batch 4, seed = base + batch index.
- Output the composite: generated inside the mask, original outside.
- Conditions: R0; each adapter with the sketch; each adapter with `present=False`.
- **Adherence:** Pearson r, over mask pixels, between PiDiNet edges of the composite and the input sketch; report gain over R0 per image.
- **LPIPS** (AlexNet), composite vs original: no-sketch harm vs R0.
- Also report the plan's set: adherence with a second extractor (Canny on the output), LPIPS and SSIM within the mask, FID with its N, local CLIP (mask crop vs noun), latency of the hooks.
- Paired bootstrap over images (10,000 resamples) for every difference. R0 outputs are identical across runs, so runs pair by image id.

Done: the decision rule (README) applied at 10k.

## Open

Shift-only FiLM (β only) ablation; more 64×64 modulation points; training on a mixture of sketch types; more than one seed; CKA.
