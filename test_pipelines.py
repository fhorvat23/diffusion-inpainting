"""The adapters inside the stock diffusers pipelines, on the tiny random pipeline (CPU, no download)."""
import pytest
import torch
import torch.nn as nn
from diffusers import StableDiffusionControlNetInpaintPipeline, StableDiffusionInpaintPipeline

import tiny
from adapters import SpatialFiLM, controlnet_cond, controlnet_from, film_cond


@pytest.fixture(scope="session")
def model(tmp_path_factory):
    return tiny.build(tmp_path_factory.mktemp("tiny-model"))


def pipe_inputs(n=1):
    g = torch.Generator().manual_seed(0)
    image = torch.rand(n, 3, tiny.SIZE, tiny.SIZE, generator=g)
    mask = torch.zeros(n, 1, tiny.SIZE, tiny.SIZE)
    mask[..., 32:96, 32:96] = 1
    sketch = torch.rand(n, 1, tiny.SIZE, tiny.SIZE, generator=g) * mask
    return image, mask, sketch, torch.ones(n, dtype=torch.bool)


def run_pipe(pipe, **kw):
    image, mask, _, _ = pipe_inputs()
    return pipe(prompt="dog", image=image, mask_image=mask, height=tiny.SIZE, width=tiny.SIZE,
                num_inference_steps=2, output_type="pt", generator=torch.Generator().manual_seed(0), **kw).images


@pytest.mark.parametrize("targets", [SpatialFiLM.TARGETS, SpatialFiLM.TARGETS_64], ids=["default", "full64"])
def test_film_in_inpaint_pipeline(model, targets):
    pipe = StableDiffusionInpaintPipeline.from_pretrained(model)
    plain = run_pipe(pipe)
    film = SpatialFiLM(pipe.unet, targets=targets)
    for g in film.gens.values():
        nn.init.normal_(g[-1].weight, std=0.1)
    film.attach(pipe.unet)
    _, mask, sketch, present = pipe_inputs()
    film.cond = film_cond(sketch, mask, present)                   # batch 1; CFG doubles it in the hook
    assert not torch.allclose(run_pipe(pipe), plain)
    film.scale = 0.0
    assert torch.equal(run_pipe(pipe), plain)


def test_controlnet_in_controlnet_inpaint_pipeline(model):
    base = StableDiffusionInpaintPipeline.from_pretrained(model)
    cn = controlnet_from(base.unet)
    pipe = StableDiffusionControlNetInpaintPipeline(**base.components, controlnet=cn)
    seen = []
    cn.register_forward_pre_hook(lambda m, args, kw: seen.append(kw["controlnet_cond"]), with_kwargs=True)
    _, mask, sketch, present = pipe_inputs()
    ctrl = controlnet_cond(sketch, mask, present)
    out = run_pipe(pipe, control_image=ctrl)
    assert out.shape == (1, 3, tiny.SIZE, tiny.SIZE)
    assert seen and all(torch.allclose(c, torch.cat([ctrl, ctrl])) for c in seen)   # unchanged, CFG-doubled
    assert torch.equal(out, run_pipe(base))                       # zero residuals at init
