# Reduced Project Plan: Sketch-Guided Inpainting with a Spatial FiLM Adapter

## Two adapters (FiLM, ControlNet), one sketch detector, one labeling method, on frozen Stable Diffusion 1.5 inpainting

> This is a scoped-down version of a larger comparative plan. It trains a FiLM adapter and, as the comparison, a ControlNet on the same data with the same training script; see §8 for what that supports.
>
> **Updated 2026-11-17.** The ControlNet arm (C1) was added after this plan was written, and the §5.3 code has known bugs. Where this file and `adapters.py` / `README.md` disagree, the code wins.

---

## 1. Goal and research question

**Question.** Can a small spatial FiLM adapter (~1M trainable parameters) add sketch control to a **frozen** SD1.5 inpainting UNet, without hurting ordinary inpainting? How does it compare with a ControlNet (≈361M trainable parameters) trained on the same data and budget?

**Deliverable.** A trained FiLM adapter and a ControlNet trained on the same data, each evaluated against the frozen model with the sketch switched off, and against each other.

**Method in one line.** A small conv generator maps `(sketch, mask)` to per-location scale γ and shift β, applied through forward hooks to five `GroupNorm` outputs of the frozen UNet: `y = (1 + γ) ⊙ h + β`, with γ = β = 0 at initialization.

---

## 2. Decisions

| Component | Choice | Why |
| :--- | :--- | :--- |
| Backbone | SD1.5 **inpainting** UNet (9-channel), frozen | It already handles background context, so the adapter only supplies the sketch. |
| Adapter | Spatial FiLM on `GroupNorm` outputs (hooks) | The method of interest; no off-the-shelf implementation, so it is the one custom module. |
| Comparison | ControlNet: trainable copy of the frozen UNet's encoder (`ControlNetModel.from_unet`, `conv_in` cut to the 4 `z_t` channels); condition = sketch + mask | Makes the comparison fair: same data, masks, sketches, loss and steps, learning rate swept per arm. |
| Edge detector | **PiDiNet** (soft edge maps), plus a thresholded copy | See §2.1. |
| Text extractor | **COCO panoptic dominant-segment label**, bare noun | Deterministic, no VLM inference. See §4. |
| Guidance | Standard text CFG only; sketch strength set by an adapter scale `s` | Avoids the two-condition CFG machinery. |
| Data | COCO train2017 images with panoptic annotations | One dataset for masks, labels, and sketches. |

### 2.1 Detector: PiDiNet vs. HED

**Neither is more "compatible" with FiLM.** The adapter only sees a single-channel map; both detectors produce one. The choice rests on precedent and convenience:

* PiDiNet is the detector behind T2I-Adapter's public sketch checkpoints and the sketch-inpainting work of Zhang et al. (2025), which also uses thresholded versions for rough sketches.
* PiDiNet loads through `controlnet_aux` (`PidiNetDetector`), as shown on the T2I-Adapter model cards.
* No source I found shows PiDiNet outperforming HED; treat it as a reasonable default, not a proven best. Swapping in HED later is a one-line change to the preprocessing.

**Still one detector:** train on a mix of PiDiNet's soft output and a hard-thresholded version of it (as Zhang et al. do), so the adapter tolerates sparse user strokes. Add light augmentation (random stroke dropout, thinning/dilation).

---

## 3. Data pipeline

### 3.1 Sample

| Symbol | Definition |
| :--- | :--- |
| `x0` | COCO image, 512×512 |
| `M` | Binary mask, 1 = region to generate |
| `x_masked`, `z_masked` | `x0 ⊙ (1 − M)` and its VAE latent (fed to the frozen UNet) |
| `c_sketch` | `E ⊙ M`, where `E = PiDiNet(x0)` |
| `c_text` | Bare category noun (§4) |

**Order of operations.** Run PiDiNet on the **unmasked** image, then multiply by the mask. Masking first creates artificial edges along the mask boundary.

### 3.2 Masks

Use two kinds only:

1. **Instance-derived masks:** a COCO instance mask, randomly dilated, so the label matches the masked content.
2. **Free-form strokes** (random brush masks), for variety.

Optional later: Zhang et al.'s *partial-object* masks (an instance mask with 50–60% of its area removed by a swept Bézier curve), which is the setting where a sketch is most useful.

### 3.3 Adapter input

`PixelUnshuffle(8)` on the 1×512×512 sketch gives 64 channels at 64×64 (each 8×8 pixel block becomes 64 channels, so thin lines survive, unlike bilinear downsampling). Concatenate the mask resized to 64×64. The generator input is therefore **65 channels at 64×64**.

---

## 4. Text extraction: panoptic dominant segment

1. If `|M| = 0`: `object`.
2. For each panoptic segment `S_k`, compute coverage `cov_k = |M ∧ S_k| / |M|` (not IoU, which penalizes small masks on large objects).
3. Take `k* = argmax cov_k` (ties: smaller segment).
4. If `cov_{k*} ≥ τ`, use the cleaned name of `S_{k*}`; otherwise `object`. Tune `τ` by inspecting samples (start around 0.3–0.5).
5. Clean names with a small hand-checked table: panoptic stuff names carry suffixes such as `-merged` and `-other` (from memory; check the annotation file).

**Prompt format:** the bare noun, e.g. `dog`, `sky`. The empty string is reserved for CFG text dropout. No VLM is used; coarse labels are an accepted limitation, and the frozen model sees the masked image for everything else.

---

## 5. Adapter

### 5.1 Targets

Five `norm1` layers (names from diffusers' `UNet2DConditionModel`). Channel counts are read from the modules; the values below are derived from the SD1.5 config. Feature-map sizes assume a 64×64 latent and are derived from the architecture.

| Layer | Channels | Feature map |
| :--- | :--- | :--- |
| `down_blocks.1.resnets.0.norm1` | 320 | 32×32 |
| `down_blocks.2.resnets.0.norm1` | 640 | 16×16 |
| `mid_block.resnets.0.norm1` | 1280 | 8×8 |
| `up_blocks.1.resnets.0.norm1` | 2560 | 16×16 |
| `up_blocks.2.resnets.0.norm1` | 1920 | 32×32 |

The decoder widths are larger than the block width because skip features are concatenated. No target sits at 64×64; adding `down_blocks.0` and `up_blocks.3` (320 and 960 channels) is an optional extension if fine detail is weak.

### 5.2 Size

Each generator is `Conv3×3(65→64) → SiLU → Conv1×1(64→2C)`. This totals about **1.06M** parameters (computed by hand; confirm with `sum(p.numel())`).

### 5.3 Code

> **Known bugs (2026-11-17):** storing `self.unet` puts the whole UNet in every checkpoint; fp32 generators fail on a bf16/fp16 UNet without autocast; the condition is not repeated to the CFG batch. All three are fixed in `adapters.py`; do not copy this code.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialFiLMAdapter(nn.Module):
    def __init__(self, unet: nn.Module, cond_channels: int = 65, hidden: int = 64,
                 targets=None):
        super().__init__()
        self.unet = unet
        self.unet.requires_grad_(False)                 # frozen backbone
        self.targets = targets or [
            "down_blocks.1.resnets.0.norm1", "down_blocks.2.resnets.0.norm1",
            "mid_block.resnets.0.norm1",
            "up_blocks.1.resnets.0.norm1", "up_blocks.2.resnets.0.norm1",
        ]
        mods = dict(unet.named_modules())
        self.gens = nn.ModuleDict({
            n.replace(".", "_"): nn.Sequential(
                nn.Conv2d(cond_channels, hidden, 3, padding=1), nn.SiLU(),
                nn.Conv2d(hidden, 2 * mods[n].num_channels, 1))
            for n in self.targets})
        for g in self.gens.values():                    # identity at init
            nn.init.zeros_(g[-1].weight); nn.init.zeros_(g[-1].bias)
        self.cond = None        # (B, 65, 64, 64); must match the UNet batch (CFG doubles it)
        self.scale = 1.0        # s = 0 reproduces the frozen model exactly
        self.handles = []

    def attach(self):
        self.detach()
        mods = dict(self.unet.named_modules())
        for n in self.targets:
            assert isinstance(mods[n], nn.GroupNorm), n
            self.handles.append(mods[n].register_forward_hook(self._hook(n)))

    def detach(self):
        for h in self.handles: h.remove()
        self.handles.clear()

    def _hook(self, name):
        gen = self.gens[name.replace(".", "_")]
        def hook(module, inputs, out):
            if self.scale == 0.0 or self.cond is None:
                return out
            c = F.interpolate(self.cond, size=out.shape[-2:], mode="area")
            gamma, beta = gen(c).chunk(2, dim=1)
            return (1 + self.scale * gamma) * out + self.scale * beta
        return hook
```

Notes: with the stock diffusers pipeline, set `adapter.cond` to the sketch/mask tensor **repeated to the CFG batch** (`torch.cat([c, c])`) before each call. At step 0 the output equals the frozen model's output (identity check).

---

## 6. Training

* **Inputs to the UNet:** `[z_t, M, z_masked]` (the released inpainting weights use this order), text embedding of the bare noun.
* **Loss:** standard ε-prediction MSE over the latent (a mask-weighted variant is an untested option if learning is slow). Use the noise schedule shipped with the model.
* **Text dropout:** 10% empty prompt (a hyperparameter), so inference can use ordinary text CFG. The adapter itself depends only on sketch and mask.
* **Trainable parameters:** the generators only (FiLM arm) or the ControlNet only (ControlNet arm). Confirm `unet` has `requires_grad=False`.
* **Learning rate:** Zhang et al. used 1e-5 (batch 16) for much larger modules initialized from UNet weights. A ~1M-parameter, from-scratch generator will probably need a higher rate; sweep three values (e.g., 1e-5, 1e-4, 5e-4) briefly **for each arm separately** and pick on validation loss and sample quality.
* **Memory:** frozen weights save optimizer and gradient memory, but gradients still flow through the UNet to the early hooks, so measure VRAM; use gradient checkpointing and accumulation if needed.
* **Scale of run:** start with a small subset to debug, then scale up. Report loss curves and sample grids at several checkpoints.

---

## 7. Evaluation

**Conditions** (same masks, seeds, prompts, sampler, and step count in every row):

| Row | Setting |
| :--- | :--- |
| R0 | Frozen model, adapter off (`s = 0`) |
| F-sketch | Adapter on (`s = 1`), real sketch |
| F-empty | Adapter on (`s = 1`), empty sketch (mask only): checks the adapter doesn't damage plain inpainting |
| F-scale | Adapter on, `s ∈ {0.5, 1.0}` (sketch-strength sweep) |
| C1 | ControlNet trained on the same data: real sketch, empty sketch, and `controlnet_conditioning_scale` ∈ {0.5, 1.0} |
| *Optional* C0 | Public ControlNet inpaint + an edge ControlNet, zero-shot: a rough reference only, not matched in training |

**Metrics**

1. **Sketch adherence (primary):** re-extract edges from the output and compare to the input sketch within the mask (edge IoU / Chamfer distance). Using PiDiNet for both can flatter the result; also report a second, independent edge extractor (e.g., Canny) as a sanity check.
2. **LPIPS** inside the mask, and PSNR/SSIM on the composite (generated pixels inside `M`, original outside). The sketch comes from the ground truth, so improvements here partly reflect information the sketch carries, not only "better generation".
3. **FID** on a fixed COCO validation subset (report its size; FID is biased at small N) and **local CLIP score** on the masked crop against the noun.
4. **Cost:** trainable parameters, peak training VRAM, and inference latency overhead of the hooks.

**Test sketches:** in-distribution PiDiNet; thresholded; and a small set (~50–100) of real hand-drawn sketches for qualitative robustness.

**Housekeeping:** dilate the conditioning mask by about one latent cell (8 px) and composite over the original outside the mask; the VAE's receptive field blurs the boundary.

**Ablation (at most one):** γ + β vs **β only** (additive), using identical generators. This is a cheap internal check of the affine-vs-additive question. Zhang et al. report an affine module beating plain addition on FID (13.94 → 10.88 without a masked-image encoder; 8.48 → 8.17 with one), though their module also has a learned gate and the result comes from a single paper on birds.

---

## 8. What this project can and cannot claim

* **Can claim:** a ~1M-parameter FiLM adapter adds (or fails to add) measurable sketch control to a frozen SD1.5 inpainting model, what it costs, and how it compares with a ControlNet trained on the same data and budget.
* **Cannot claim:** that FiLM beats ControlNet in general (one dataset, one sketch type, ~340× different sizes), anything about T2I-Adapter, or that affine beats additive in general.
* **Novelty:** Zhang et al. (2025) already use SD1.5, a sketch, a mask, and affine GroupNorm modulation. The difference here is a minimal frozen-backbone adapter and a sketch-adherence metric. Run a literature check before claiming novelty.

### What was cut from the full plan

| Dropped | Reason |
| :--- | :--- |
| T2I-Adapter arm | Needs its own training run and wiring. (The ControlNet arm was restored on 2026-11-17.) |
| 9-channel sketch fine-tune | Most expensive run (≈859.5M trainable parameters). |
| Track B (adapter supplies the background) | Requires a 4-channel base and extra encoders. |
| VLM captions | Extra preprocessing; coarse labels are enough for a first result. |
| Two-condition CFG (separate sketch and text scales) | The adapter scale `s` gives a sketch-strength knob with one text CFG. |
| Multiple detectors and sketch ablations | One detector with a thresholded variant. |
| H1 suppression test | Needs a ControlNet baseline to be meaningful. |

---

## 9. Plan

```
[0 Setup]   Pin model sources; install diffusers + controlnet_aux; set seeds
     │       Run the frozen model on sample (image, mask, noun) triples
[1 Data]    Masks, PiDiNet maps (soft + thresholded), panoptic labels, PixelUnshuffle
     │
[2 Adapter] Implement SpatialFiLMAdapter and the ControlNet copy; identity check for both (output == R0)
     │
[3 Train]   Per-arm LR sweep, then main runs for both arms with checkpoints
     │
[4 Eval]    R0 / F / C1 (sketch, empty, scale), metrics, optional β-only ablation
     │
[5 Report]  Results, failure cases, literature check
```

**Model sources.** The original `runwayml/stable-diffusion-inpainting` Hugging Face repository was taken down; use a pinned mirror such as `sd-legacy/stable-diffusion-inpainting` (a mirror, per its model card) and confirm the license (CreativeML OpenRAIL-M).

**Main risks.** (1) Five coarse hook sites may give weak control: add the 64×64 layers or widen the generators. (2) Label noise from coarse segments. (3) Dense detector sketches vs. sparse user strokes: mitigated by thresholded training variants. (4) Hook behavior with CFG batching: duplicate the condition tensor.

---

## 10. References (only those this project needs)

1. Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR, pp. 10684–10695. (SD1.5 backbone.)
2. Park, T., Liu, M.-Y., Wang, T.-C., & Zhu, J.-Y. (2019). *Semantic Image Synthesis with Spatially-Adaptive Normalization.* CVPR, pp. 2337–2346. (Spatially varying γ/β.)
3. Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018). *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI, 32(1). (Feature-wise affine modulation.)
4. Su, Z., Liu, W., Yu, Z., Hu, D., Liao, Q., Tian, Q., Pietikäinen, M., & Liu, L. (2021). *Pixel Difference Networks for Efficient Edge Detection.* ICCV, pp. 5117–5127. (PiDiNet.)
5. Zhang, Y., Liu, Y., & Wu, Q. (2025). *Recovering Partially Corrupted Major Objects through Tri-modality Based Image Completion.* arXiv:2503.07047. (Closest prior work: sketch inpainting on SD1.5 with affine modulation; sketch types, partial masks, learning rate.)
6. Zhang, L., Rao, A., & Agrawala, M. (2023). *Adding Conditional Control to Text-to-Image Diffusion Models.* ICCV, pp. 3836–3847. (Zero-initialization idea; optional zero-shot baseline.)
7. Ho, J., & Salimans, T. (2021). *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models (arXiv:2207.12598).
8. Shi, W., Caballero, J., Huszár, F., Totz, J., Aitken, A. P., Bishop, R., Rueckert, D., & Wang, Z. (2016). *Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network.* CVPR, pp. 1874–1883. (Pixel shuffle; PixelUnshuffle is its inverse.)
9. Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). *Microsoft COCO: Common Objects in Context.* ECCV, pp. 740–755.
10. Kirillov, A., He, K., Girshick, R., Rother, C., & Dollár, P. (2019). *Panoptic Segmentation.* CVPR. (Panoptic annotations.)
11. Zhang, R., Isola, P., Efros, A. A., Shechtman, E., & Wang, O. (2018). *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric.* CVPR. (LPIPS.)
12. Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS 30. (FID.)
13. Radford, A., Kim, J. W., Hallacy, C., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision.* ICML, pp. 8748–8763. (CLIP, for the local CLIP score.)

**To confirm before finalizing the bibliography:** reference 2's page range and the details of references 3, 10 and 11.
