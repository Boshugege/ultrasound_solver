"""Hand scattering on top of a frozen, pretrained finite-aperture response."""
from dataclasses import asdict, dataclass

import torch
from torch import nn

from algorithm.training.no_hand_surrogate import NoHandConfig, NoHandResponseSurrogate


@dataclass(frozen=True)
class StagedHandConfig:
    width: int = 128
    geometry_width: int = 64
    depth: int = 3
    bands: int = 4
    dropout: float = 0.05
    coordinate_scale_m: float = 0.1


class StagedHandSurrogate(nn.Module):
    """Predict additive complex corrections, retaining H0 exactly when absent.

    No multiplication/division by H0 is used to parameterize the correction:
    finite-aperture response zeros must not suppress hand scattering.
    """
    def __init__(self, base, geometry_mean=None, geometry_std=None, config=None):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.config = config or StagedHandConfig()
        self.register_buffer("geometry_mean", torch.zeros(58) if geometry_mean is None else geometry_mean.clone())
        self.register_buffer("geometry_std", torch.ones(58) if geometry_std is None else geometry_std.clone())
        self.register_buffer("frequencies", 2.0 ** torch.arange(self.config.bands))
        self.geometry_encoder = nn.Sequential(
            nn.Linear(58, self.config.geometry_width), nn.SiLU(),
            nn.Linear(self.config.geometry_width, self.config.geometry_width), nn.SiLU())
        # Absolute target + target relative to wrist + emitter relative to wrist.
        coord_dim = 9 * (1 + 2*self.config.bands)
        self.base_projection = nn.Linear(self.base.config.width, 16)
        input_dim = coord_dim + self.config.geometry_width + 16
        layers = [nn.Linear(input_dim, self.config.width), nn.SiLU()]
        for _ in range(self.config.depth-1):
            layers.extend([nn.Linear(self.config.width, self.config.width), nn.SiLU(),
                           nn.Dropout(self.config.dropout)])
        self.residual_encoder = nn.Sequential(*layers)
        self.residual_head = nn.Linear(self.config.width, 2)
        # Stage transition initially reproduces the accepted no-hand model.
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, targets, geometry=None, root_translation=None, has_hand=True):
        unbatched = targets.ndim == 2
        if unbatched:
            targets = targets.unsqueeze(0)
        if targets.ndim != 3 or targets.shape[-1] != 3:
            raise ValueError("targets must be (T,3) or (B,T,3)")
        # Do not use no_grad: keep derivatives with respect to target coordinates.
        h0, latent = self.base(targets, return_latent=True)
        if isinstance(has_hand, bool) and not has_hand:
            response, delta = h0, torch.zeros_like(h0)
        else:
            if geometry is None or root_translation is None:
                raise ValueError("Hand geometry and root translation are required")
            if geometry.ndim == 1:
                geometry = geometry.unsqueeze(0)
            if root_translation.ndim == 1:
                root_translation = root_translation.unsqueeze(0)
            b, t, e = h0.shape
            geometry = geometry.expand(b, -1)
            root_translation = root_translation.expand(b, -1)
            g = self.geometry_encoder((geometry-self.geometry_mean)/self.geometry_std)
            target_abs = targets[:, :, None].expand(b, t, e, 3)
            target_rel = target_abs - root_translation[:, None, None]
            emitter_rel = (self.base.centers_m[None, None] -
                           root_translation[:, None, None]).expand_as(target_abs)
            coords = torch.cat([target_abs, target_rel, emitter_rel], -1) / self.config.coordinate_scale_m
            phases = coords[..., None] * self.frequencies * (2*torch.pi)
            features = torch.cat([coords, phases.sin().flatten(-2), phases.cos().flatten(-2),
                                  g[:, None, None].expand(b, t, e, -1),
                                  self.base_projection(latent)], -1)
            envelope = torch.view_as_complex(self.residual_head(self.residual_encoder(features)).contiguous())
            # Physical scale exp(ikr)/r, not H0: the residual can remain nonzero
            # even when an aperture directivity zero makes H0 vanish.
            _, distance = self.base.pair_features(targets)
            delta = envelope * torch.polar(1/distance, self.base.wave_number*distance) * self.base.amplitudes
            mask = torch.as_tensor(has_hand, device=targets.device, dtype=targets.dtype)
            if mask.ndim == 1:
                mask = mask[:, None, None]
            delta = delta * mask
            response = h0 + delta
        result = {"response": response, "base_response": h0, "delta": delta,
                  "phase": -torch.angle(response)}
        return {k: v.squeeze(0) for k, v in result.items()} if unbatched else result

    def metadata(self):
        return {"hand_config": asdict(self.config), "base_metadata": self.base.checkpoint_metadata(),
                "geometry_mean": self.geometry_mean.detach().cpu(),
                "geometry_std": self.geometry_std.detach().cpu()}


def load_staged_hand_checkpoint(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=False)
    meta = saved["base_metadata"]
    base = NoHandResponseSurrogate(meta["centers_m"], meta["wave_number"],
                                    meta["amplitudes"], NoHandConfig(**meta["config"]))
    model = StagedHandSurrogate(base, saved["geometry_mean"], saved["geometry_std"],
                               StagedHandConfig(**saved["hand_config"])).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()
