import copy

import pytest
import torch
import torch.nn as nn
from diffusers import ControlNetModel, UNet2DConditionModel

from adapters import (FILM_COND_CHANNELS, SpatialFiLM, controlnet_cond, controlnet_from, predict_noise,
                      film_cond)

B, H, CTX = 2, 16, 32
CHANNELS = (32, 64, 128, 256, 192)  # hook-target channels of the tiny config


@pytest.fixture(scope="module")
def unet():
    torch.manual_seed(0)
    u = UNet2DConditionModel(
        sample_size=H, in_channels=9, out_channels=4, layers_per_block=2,
        block_out_channels=(32, 64, 128, 128), cross_attention_dim=CTX, attention_head_dim=8,
        down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
        up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3)
    return u.eval().requires_grad_(False)


@pytest.fixture
def film(unet):
    torch.manual_seed(1)
    f = SpatialFiLM(unet)
    yield f
    f.detach()


def inputs(n, dtype=torch.float32):
    g = torch.Generator().manual_seed(2)
    x = torch.randn(n, 9, H, H, generator=g)
    ctx = torch.randn(n, 7, CTX, generator=g)
    return x.to(dtype), ctx.to(dtype)


def triple(n):
    """A random (sketch, mask, present) at pixel resolution 8H, all sketches present."""
    g = torch.Generator().manual_seed(3)
    sketch = torch.rand(n, 1, 8 * H, 8 * H, generator=g)
    mask = (torch.rand(n, 1, 8 * H, 8 * H, generator=g) > 0.5).float()
    return sketch, mask, torch.ones(n, dtype=torch.bool)


def cond(n):
    return film_cond(*triple(n))


def run(unet, n, dtype=torch.float32):
    x, ctx = inputs(n, dtype)
    return unet(x, 10, encoder_hidden_states=ctx).sample


def randomize(film):
    for g in film.gens.values():
        nn.init.normal_(g[-1].weight, std=0.1)
        nn.init.normal_(g[-1].bias, std=0.1)


@torch.no_grad()
def test_identity_at_init(unet, film):
    plain = run(unet, B)
    film.attach(unet)
    film.cond = cond(B)
    assert torch.equal(run(unet, B), plain)


@torch.no_grad()
def test_scale_zero_is_plain(unet, film):
    plain = run(unet, B)
    randomize(film)
    film.attach(unet)
    film.cond = cond(B)
    film.scale = 0.0
    assert torch.equal(run(unet, B), plain)
    film.scale = 1.0
    assert not torch.allclose(run(unet, B), plain)


@torch.no_grad()
def test_detach_and_double_attach(unet, film):
    plain = run(unet, B)
    randomize(film)
    film.cond = cond(B)
    film.attach(unet)
    once = run(unet, B)
    film.attach(unet)
    assert len(film._handles) == len(SpatialFiLM.TARGETS)
    assert torch.equal(run(unet, B), once)
    film.detach()
    assert torch.equal(run(unet, B), plain)


@torch.no_grad()
def test_cfg_batch_repeat(unet, film):
    randomize(film)
    film.attach(unet)
    c = cond(B)
    film.cond = c
    repeated = run(unet, 2 * B)
    film.cond = torch.cat([c, c])
    assert torch.equal(repeated, run(unet, 2 * B))
    film.cond = cond(2)
    with pytest.raises(ValueError, match="does not divide"):
        run(unet, 3)


@torch.no_grad()
def test_bad_cond_raises(unet, film):
    film.attach(unet)
    film.cond = torch.randn(B, 64, H, H)
    with pytest.raises(ValueError, match="cond must be"):
        run(unet, B)


def test_rejects_non_groupnorm_target(unet):
    bad = copy.deepcopy(unet)
    bad.mid_block.resnets[0].norm1 = nn.Identity()
    with pytest.raises(TypeError, match="mid_block"):
        SpatialFiLM(bad)


@torch.no_grad()
def test_bf16_unet_fp32_generators(unet, film):
    u16 = copy.deepcopy(unet).to(torch.bfloat16)
    randomize(film)
    film.attach(u16)
    film.cond = cond(B)
    out = run(u16, B, torch.bfloat16)
    assert out.dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in film.parameters())
    assert torch.isfinite(out).all()


def test_grads_reach_generators_only(unet, film):
    randomize(film)
    film.attach(unet)
    film.cond = cond(B)
    run(unet, B).square().mean().backward()
    for name, p in film.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    assert all(p.grad is None for p in unet.parameters())


def test_state_dict_holds_only_generators(film):
    sd = film.state_dict()
    assert all(k.startswith("gens.") for k in sd)
    cin, hid = FILM_COND_CHANNELS, 64
    expected = sum(9 * cin * hid + hid + 2 * c * hid + 2 * c for c in CHANNELS)
    assert sum(t.numel() for t in sd.values()) == expected


# --- ControlNet ---

def cn_forward(cn, unet, n):
    x, ctx = inputs(n)
    down, mid = cn(x[:, :4], 10, encoder_hidden_states=ctx, controlnet_cond=controlnet_cond(*triple(n)),
                   return_dict=False)
    out = unet(x, 10, encoder_hidden_states=ctx, down_block_additional_residuals=down,
               mid_block_additional_residual=mid).sample
    return down, mid, out


@pytest.fixture
def cn(unet):
    torch.manual_seed(5)
    return controlnet_from(unet).eval()


def test_controlnet_conv_in_is_zt_slice(unet, cn, tmp_path):
    assert cn.conv_in.in_channels == 4 and cn.config.in_channels == 4
    assert torch.equal(cn.conv_in.weight, unet.conv_in.weight[:, :4])
    assert torch.equal(cn.conv_in.bias, unet.conv_in.bias)
    cn.save_pretrained(tmp_path)
    loaded = ControlNetModel.from_pretrained(tmp_path)
    assert torch.equal(loaded.conv_in.weight, cn.conv_in.weight)


def test_controlnet_rejects_non_inpainting_unet():
    u4 = UNet2DConditionModel(sample_size=8, in_channels=4, block_out_channels=(32, 64),
                              cross_attention_dim=CTX, layers_per_block=1,
                              down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                              up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"))
    with pytest.raises(ValueError, match="9-channel"):
        controlnet_from(u4)


@torch.no_grad()
def test_controlnet_identity_at_init(unet, cn):
    plain = run(unet, B)
    down, mid, out = cn_forward(cn, unet, B)
    assert len(down) == 12
    assert all(not r.any() for r in (*down, mid))
    assert torch.equal(out, plain)


def test_controlnet_grads(unet, cn):
    for m in (*cn.controlnet_down_blocks, cn.controlnet_mid_block):
        nn.init.normal_(m.weight, std=0.1)
    cn_forward(cn, unet, B)[2].square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in cn.controlnet_cond_embedding.parameters())
    assert all(p.grad is None for p in unet.parameters())


# --- Condition builders ---

def test_film_cond_layout():
    sketch = torch.zeros(2, 1, 32, 48)
    sketch[0, 0, 13, 21] = 1.0                       # block (1, 2), offset (5, 5)
    mask = torch.zeros_like(sketch)
    mask[:, :, :8, :4] = 1.0                         # half of block (0, 0)
    c = film_cond(sketch, mask, torch.tensor([True, True]))
    assert c.shape == (2, FILM_COND_CHANNELS, 4, 6)
    assert c[0, 5 * 8 + 5, 1, 2] == 1 and c[0, :64].sum() == 1
    assert c[:, 64, 0, 0].eq(0.5).all() and c[:, 64].sum() == 1.0
    assert c[:, 65].eq(1).all()


def test_absent_sketch_is_zeroed_and_flagged():
    sketch, mask, _ = triple(2)
    present = torch.tensor([True, False])
    f, c = film_cond(sketch, mask, present), controlnet_cond(sketch, mask, present)
    assert f[1, :64].eq(0).all() and f[1, 65].eq(0).all()
    assert torch.equal(f[0, :64], torch.pixel_unshuffle(sketch[:1], 8)[0])
    assert torch.equal(f[:, 64], film_cond(sketch, mask, torch.tensor([True, True]))[:, 64])
    assert c.shape == (2, 3, 8 * H, 8 * H)
    assert torch.equal(c[0, 0], sketch[0, 0]) and c[1, 0].eq(0).all()
    assert torch.equal(c[:, 1:2], mask)
    assert c[0, 2].eq(1).all() and c[1, 2].eq(0).all()


@pytest.mark.parametrize("build", [film_cond, controlnet_cond])
@pytest.mark.parametrize("change, match", [
    (lambda s, m, p: (s.repeat(1, 2, 1, 1), m, p), "sketch must be"),
    (lambda s, m, p: (s.long(), m, p), "sketch must be"),
    (lambda s, m, p: (s, m[..., :8], p), "mask must match"),
    (lambda s, m, p: (s[..., :12], m[..., :12], p), "multiples of 8"),
    (lambda s, m, p: (s, m, p.float()), "present must be"),
    (lambda s, m, p: (s, m, p[:1]), "present must be"),
    (lambda s, m, p: (s * 2, m, p), "sketch values"),
    (lambda s, m, p: (s, m - 1, p), "mask values"),
])
def test_cond_validation(build, change, match):
    with pytest.raises(ValueError, match=match):
        build(*change(*triple(2)))


# --- predict_noise ---

def pn(unet, adapter, n=B, scale=1.0):
    x, ctx = inputs(n)
    return predict_noise(unet, adapter, x, 10, ctx, *triple(n), scale=scale)


@torch.no_grad()
def test_predict_noise_identity_and_scale_zero(unet, film, cn):
    plain = run(unet, B)
    assert torch.equal(pn(unet, None), plain)
    film.attach(unet)
    assert torch.equal(pn(unet, film), plain) and torch.equal(pn(unet, cn), plain)
    randomize(film)
    for m in (*cn.controlnet_down_blocks, cn.controlnet_mid_block):
        nn.init.normal_(m.weight, std=0.1)
    for adapter in (film, cn):
        assert not torch.allclose(pn(unet, adapter), plain)
        assert torch.equal(pn(unet, adapter, scale=0.0), plain)
    assert film.cond is None                                   # cleared after each call


def test_predict_noise_errors(unet, film):
    with pytest.raises(RuntimeError, match="not attached"):
        pn(unet, film)
    with pytest.raises(TypeError, match="unknown adapter"):
        pn(unet, nn.Identity())
    x, ctx = inputs(B)
    with pytest.raises(ValueError, match="9"):
        predict_noise(unet, None, x[:, :4], 10, ctx, *triple(B))


# --- FiLM with the two 64x64 targets added ------------------------------------------------------

@torch.no_grad()
def test_full64_identity_at_init_and_acts_at_full_resolution(unet):
    plain = run(unet, B)
    f = SpatialFiLM(unet, targets=SpatialFiLM.TARGETS_64)
    f.attach(unet)
    f.cond = cond(B)
    assert len(f._handles) == 7
    assert torch.equal(run(unet, B), plain)
    # only the two new generators perturbed: the output must change
    for name in ("down_blocks.0.resnets.0.norm1", "up_blocks.3.resnets.0.norm1"):
        g = f.gens[name.replace(".", "_")]
        nn.init.normal_(g[-1].weight, std=0.1)
    assert not torch.equal(run(unet, B), plain)
    f.detach()


def test_from_state_dict_restores_targets(unet):
    for targets in (SpatialFiLM.TARGETS, SpatialFiLM.TARGETS_64):
        f = SpatialFiLM(unet, targets=targets)
        randomize(f)
        g = SpatialFiLM.from_state_dict(unet, f.state_dict())
        assert g.targets == f.targets
        assert all(torch.equal(a, b) for a, b in zip(f.state_dict().values(), g.state_dict().values()))


def test_from_state_dict_rejects_unknown_target(unet):
    sd = SpatialFiLM(unet).state_dict()
    sd["gens.down_blocks_9_x.0.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="unknown FiLM targets"):
        SpatialFiLM.from_state_dict(unet, sd)
