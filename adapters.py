"""Sketch adapters for a frozen SD1.5 inpainting UNet.

SpatialFiLM: per-location (gamma, beta) on GroupNorm outputs,
y = out * (1 + s*gamma) + s*beta, with gamma = beta = 0 at init (identity).
The UNet is never stored on the module, so state_dict() holds only the generators.

controlnet_from: a ControlNet copied from the UNet's encoder, taking only the 4-channel z_t.

film_cond / controlnet_cond: build each adapter's condition from the same
(sketch, mask, present) triple, so both arms see identical information.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import ControlNetModel, UNet2DConditionModel

FILM_COND_CHANNELS = 66  # PixelUnshuffle(8) sketch (64) + mask + sketch-present flag
CN_COND_CHANNELS = 3     # sketch, mask, sketch-present flag, at pixel resolution


def _checked_sketch(sketch: torch.Tensor, mask: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """Validate the triple; return the sketch zeroed where present is False."""
    if sketch.ndim != 4 or sketch.shape[1] != 1 or not sketch.is_floating_point():
        raise ValueError(f"sketch must be float [B, 1, H, W], got {tuple(sketch.shape)} {sketch.dtype}")
    if mask.shape != sketch.shape or mask.dtype != sketch.dtype:
        raise ValueError(f"mask must match sketch {tuple(sketch.shape)} {sketch.dtype}, "
                         f"got {tuple(mask.shape)} {mask.dtype}")
    if sketch.shape[-2] % 8 or sketch.shape[-1] % 8:
        raise ValueError(f"H and W must be multiples of 8, got {tuple(sketch.shape[-2:])}")
    if present.shape != sketch.shape[:1] or present.dtype != torch.bool:
        raise ValueError(f"present must be bool [B], got {tuple(present.shape)} {present.dtype}")
    for name, t in (("sketch", sketch), ("mask", mask)):
        if t.min() < 0 or t.max() > 1:
            raise ValueError(f"{name} values must be in [0, 1]")
    return sketch * present.view(-1, 1, 1, 1)


def film_cond(sketch: torch.Tensor, mask: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] sketch and mask, [B] bool present -> [B, 66, H/8, W/8] for SpatialFiLM.cond."""
    sketch = _checked_sketch(sketch, mask, present)
    size = (sketch.shape[-2] // 8, sketch.shape[-1] // 8)
    flag = present.to(sketch.dtype).view(-1, 1, 1, 1).expand(-1, 1, *size)
    return torch.cat([F.pixel_unshuffle(sketch, 8),
                      F.interpolate(mask, size=size, mode="area"), flag], dim=1)


def controlnet_cond(sketch: torch.Tensor, mask: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] sketch and mask, [B] bool present -> [B, 3, H, W] for the ControlNet."""
    sketch = _checked_sketch(sketch, mask, present)
    flag = present.to(sketch.dtype).view(-1, 1, 1, 1).expand_as(sketch)
    return torch.cat([sketch, mask, flag], dim=1)


def controlnet_from(unet: UNet2DConditionModel,
                    conditioning_channels: int = CN_COND_CHANNELS) -> ControlNetModel:
    """Copy the 9-channel inpainting UNet's encoder; keep conv_in's z_t slice only.

    diffusers' ControlNet inpaint pipeline feeds the ControlNet the 4-channel latent.
    """
    if unet.config.in_channels != 9:
        raise ValueError(f"expected a 9-channel inpainting UNet, got {unet.config.in_channels}")
    cn = ControlNetModel.from_unet(unet, conditioning_channels=conditioning_channels)
    old = cn.conv_in
    new = nn.Conv2d(4, old.out_channels, old.kernel_size, padding=old.padding,
                    dtype=old.weight.dtype, device=old.weight.device)
    with torch.no_grad():
        new.weight.copy_(old.weight[:, :4])
        new.bias.copy_(old.bias)
    cn.conv_in = new
    cn.register_to_config(in_channels=4)
    return cn


def _key(name: str) -> str:
    return name.replace(".", "_")


def _norm(unet: nn.Module, name: str) -> nn.GroupNorm:
    m = dict(unet.named_modules()).get(name)
    if not isinstance(m, nn.GroupNorm):
        raise TypeError(f"{name}: expected nn.GroupNorm, got {type(m).__name__}")
    return m


class SpatialFiLM(nn.Module):
    TARGETS = ("down_blocks.1.resnets.0.norm1", "down_blocks.2.resnets.0.norm1",
               "mid_block.resnets.0.norm1",
               "up_blocks.1.resnets.0.norm1", "up_blocks.2.resnets.0.norm1")
    # Also modulate the two full-latent-resolution (64x64) blocks, 320 and 960 channels: the better variant.
    TARGETS_64 = TARGETS + ("down_blocks.0.resnets.0.norm1", "up_blocks.3.resnets.0.norm1")
    TARGET_SETS = {"default": TARGETS, "full64": TARGETS_64}

    def __init__(self, unet: nn.Module, cond_channels: int = FILM_COND_CHANNELS, hidden: int = 64,
                 targets: tuple[str, ...] = TARGETS):
        super().__init__()
        self.cond_channels = cond_channels
        self.targets = tuple(targets)
        gens = {}
        for name in self.targets:
            last = nn.Conv2d(hidden, 2 * _norm(unet, name).num_channels, 1)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            gens[_key(name)] = nn.Sequential(
                nn.Conv2d(cond_channels, hidden, 3, padding=1), nn.SiLU(), last)
        self.gens = nn.ModuleDict(gens)
        self.cond: torch.Tensor | None = None  # [B, cond_channels, H_lat, W_lat]
        self.scale: float = 1.0
        self._handles = []

    def attach(self, unet: nn.Module) -> None:
        self.detach()  # re-attaching never double-registers
        for name in self.targets:
            norm = _norm(unet, name)
            gen = self.gens[_key(name)]
            if 2 * norm.num_channels != gen[-1].out_channels:
                raise ValueError(f"{name}: UNet has {norm.num_channels} channels, "
                                 f"generator built for {gen[-1].out_channels // 2}")
            self._handles.append(norm.register_forward_hook(self._hook(gen)))

    @classmethod
    def from_state_dict(cls, unet: nn.Module, state: dict, **kw) -> "SpatialFiLM":
        """Build with the targets a saved state_dict was trained with, then load it."""
        known = {_key(n): n for n in cls.TARGETS_64}
        keys = {k.split(".")[1] for k in state if k.startswith("gens.")}
        if not keys <= known.keys():
            raise ValueError(f"unknown FiLM targets in checkpoint: {sorted(keys - known.keys())}")
        film = cls(unet, targets=tuple(n for n in cls.TARGETS_64 if _key(n) in keys), **kw)
        film.load_state_dict(state)
        return film

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _hook(self, gen: nn.Sequential):
        def hook(module, inputs, out):
            s, c = self.scale, self.cond
            if s == 0 or c is None:
                return out
            if c.ndim != 4 or c.shape[1] != self.cond_channels or not c.is_floating_point():
                raise ValueError(f"cond must be float [B, {self.cond_channels}, H, W], "
                                 f"got {tuple(c.shape)} {c.dtype}")
            b, n = c.shape[0], out.shape[0]
            if n % b:
                raise ValueError(f"cond batch {b} does not divide UNet batch {n}")
            c = c.to(gen[0].weight.dtype)
            c = F.interpolate(c, size=out.shape[-2:], mode="area").repeat(n // b, 1, 1, 1)
            gamma, beta = gen(c).to(out.dtype).chunk(2, dim=1)
            return out * (1 + s * gamma) + s * beta
        return hook


def predict_noise(unet: UNet2DConditionModel, adapter, x: torch.Tensor, t, text: torch.Tensor,
                  sketch: torch.Tensor, mask: torch.Tensor, present: torch.Tensor,
                  scale: float = 1.0) -> torch.Tensor:
    """One UNet prediction for any arm, so training and evaluation never branch on it.

    x: the 9-channel [z_t, M, z_masked] input; sketch, mask: [B,1,H,W] at pixel resolution;
    present: [B] bool. adapter: None (R0), an attached SpatialFiLM, or a ControlNetModel.
    """
    if x.ndim != 4 or x.shape[1] != 9:
        raise ValueError(f"x must be [B, 9, h, w], got {tuple(x.shape)}")
    if adapter is None:
        return unet(x, t, encoder_hidden_states=text).sample
    if isinstance(adapter, SpatialFiLM):
        if not adapter._handles:
            raise RuntimeError("SpatialFiLM is not attached; call film.attach(unet) first")
        adapter.cond, adapter.scale = film_cond(sketch, mask, present), scale
        try:
            return unet(x, t, encoder_hidden_states=text).sample
        finally:
            adapter.cond = None
    if isinstance(adapter, ControlNetModel):
        down, mid = adapter(x[:, :4], t, encoder_hidden_states=text,
                            controlnet_cond=controlnet_cond(sketch, mask, present),
                            conditioning_scale=scale, return_dict=False)
        return unet(x, t, encoder_hidden_states=text, down_block_additional_residuals=down,
                    mid_block_additional_residual=mid).sample
    raise TypeError(f"unknown adapter {type(adapter).__name__}")
