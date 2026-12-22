"""Build a tiny, randomly initialised SD1.5-inpainting-shaped pipeline on disk.

For CPU smoke tests of every script; no download. Same module names, 9-channel UNet,
VAE scale factor 8, CLIP text encoder and tokenizer. Outputs are noise, by design.

    python tiny.py runs/tiny-model
"""
import json
import string
import sys
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionInpaintPipeline, UNet2DConditionModel
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

SIZE = 128  # pixels; latent 16x16


def _tokenizer(tmp: Path) -> CLIPTokenizer:
    chars = string.ascii_lowercase + string.digits + string.punctuation
    vocab = ["<|startoftext|>", "<|endoftext|>"] + [t for c in chars for t in (c, c + "</w>")]
    (tmp / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(vocab)}))
    (tmp / "merges.txt").write_text("#version: 0.2\n")
    return CLIPTokenizer(tmp / "vocab.json", tmp / "merges.txt", model_max_length=77)


def build(out: str | Path, seed: int = 0) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    tok = _tokenizer(out)
    text = CLIPTextModel(CLIPTextConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=37, num_attention_heads=4,
        num_hidden_layers=2, max_position_embeddings=77, bos_token_id=0, eos_token_id=1, pad_token_id=1))
    unet = UNet2DConditionModel(
        sample_size=SIZE // 8, in_channels=9, out_channels=4, layers_per_block=2,
        block_out_channels=(32, 64, 128, 128), cross_attention_dim=32, attention_head_dim=8,
        down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
        up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3)
    vae = AutoencoderKL(
        in_channels=3, out_channels=3, latent_channels=4, layers_per_block=1,
        block_out_channels=(8, 16, 16, 16), norm_num_groups=8, sample_size=SIZE,
        down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
        scaling_factor=0.18215)
    sched = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                          clip_sample=False, set_alpha_to_one=False, steps_offset=1)
    pipe = StableDiffusionInpaintPipeline(
        vae=vae, text_encoder=text, tokenizer=tok, unet=unet, scheduler=sched,
        safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipe.save_pretrained(out)
    (out / "vocab.json").unlink()
    (out / "merges.txt").unlink()
    return out


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "runs/tiny-model"))
