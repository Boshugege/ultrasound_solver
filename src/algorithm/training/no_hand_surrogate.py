"""Reusable no-hand response encoder, with an analytic propagation carrier.

The learned complex envelope includes finite-aperture directivity and near-field
corrections. No teacher response is used as input. This version supports identical
horizontal circular apertures on the single z=0 rigid baffle only.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class NoHandConfig:
    width: int = 64
    depth: int = 3
    distance_scale_m: float = 0.1


class NoHandResponseSurrogate(nn.Module):
    def __init__(self, centers_m, wave_number, amplitudes=None, config=None):
        super().__init__()
        self.config = config or NoHandConfig()
        centers = torch.as_tensor(centers_m, dtype=torch.float32)
        if centers.ndim != 2 or centers.shape[1] != 3 or not torch.all(centers[:, 2] == 0):
            raise ValueError("Expected (E,3) horizontal baffle centers at z=0")
        self.register_buffer("centers_m", centers.clone())
        gain = torch.ones(len(centers)) if amplitudes is None else torch.as_tensor(amplitudes).float()
        if gain.shape != (len(centers),) or not torch.isfinite(gain).all() or (gain < 0).any():
            raise ValueError("Expected finite nonnegative fixed emitter gains")
        self.register_buffer("amplitudes", gain.clone())
        self.wave_number = float(wave_number)
        layers = [nn.Linear(5, self.config.width), nn.SiLU()]
        for _ in range(self.config.depth - 1):
            layers.extend([nn.Linear(self.config.width, self.config.width), nn.SiLU()])
        self.coordinate_encoder = nn.Sequential(*layers)
        self.response_head = nn.Linear(self.config.width, 2)

    def pair_features(self, targets):
        delta = targets[..., None, :] - self.centers_m
        r = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1e-6)
        # Circular-aperture symmetry is exact for this stage; keep the encoder
        # output accessible to the future hand-conditioned residual decoder.
        cosine = delta[..., 2] / r
        scaled_r = r / self.config.distance_scale_m
        features = torch.stack([cosine, cosine.square(), scaled_r,
                                1 / scaled_r, delta[..., 2] / self.config.distance_scale_m], -1)
        return features, r

    def forward(self, targets, return_latent=False):
        features, distance = self.pair_features(targets)
        latent = self.coordinate_encoder(features)
        envelope = torch.view_as_complex(self.response_head(latent).contiguous())
        carrier = torch.polar(1 / distance, self.wave_number * distance)
        response = envelope * carrier * self.amplitudes
        return (response, latent) if return_latent else response

    def checkpoint_metadata(self):
        return {"config": asdict(self.config), "wave_number": self.wave_number,
                "centers_m": self.centers_m.detach().cpu(),
                "amplitudes": self.amplitudes.detach().cpu()}


def load_no_hand_checkpoint(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=False)
    model = NoHandResponseSurrogate(saved["centers_m"], saved["wave_number"],
                                    saved["amplitudes"], NoHandConfig(**saved["config"])).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()
