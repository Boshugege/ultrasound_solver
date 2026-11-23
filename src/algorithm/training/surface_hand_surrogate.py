"""Local-surface and signed-ray-distance hand response surrogate (v3).

Frozen aperture H0 + ray correction + learned surface density integrated with
the half-space normal Green derivative. This is an inductive bias, not a BEM solve.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn

from algorithm.training.no_hand_surrogate import NoHandConfig, NoHandResponseSurrogate
from algorithm.training.surface_hand_geometry import ray_sample_points


@dataclass(frozen=True)
class SurfaceHandConfig:
    width: int = 64
    neighbors: int = 16
    message_layers: int = 2
    ray_samples: int = 48
    emitter_chunk: int = 32
    target_chunk: int = 32
    coordinate_scale_m: float = .1
    distance_floor_m: float = 1e-5


def mlp(input_dim, width, output_dim):
    return nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(),
                         nn.Linear(width, output_dim))


def normal_green_kernel(targets, points, normals, wave_number, distance_floor=1e-5):
    """dG_half(x,s)/dn_s, shape (B,T,P), including reflected source normals."""
    result = torch.zeros((*targets.shape[:2], points.shape[1]),
                         dtype=torch.complex64, device=targets.device)
    for sign in (points.new_tensor([1, 1, 1]), points.new_tensor([1, 1, -1])):
        source, normal = points*sign, normals*sign
        delta = targets[:, :, None]-source[:, None]
        r = torch.linalg.vector_norm(delta, dim=-1).clamp_min(distance_floor)
        dot = (delta*normal[:, None]).sum(-1)
        result = result + torch.exp(1j*wave_number*r)*(1-1j*wave_number*r)*dot/(4*torch.pi*r**3)
    return result


class SurfaceHandSurrogate(nn.Module):
    """Batched world-geometry interface; no MANO convention is needed at inference."""
    def __init__(self, base, config=None):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.config = config or SurfaceHandConfig()
        c = self.config
        if c.neighbors < 1 or c.ray_samples < 2 or min(c.emitter_chunk, c.target_chunk) < 1:
            raise ValueError("Invalid graph/ray/chunk settings")
        self.point_encoder = mlp(8, c.width, c.width)
        self.messages = nn.ModuleList([mlp(2*c.width+8, c.width, c.width)
                                       for _ in range(c.message_layers)])
        self.updates = nn.ModuleList([mlp(2*c.width, c.width, c.width)
                                      for _ in range(c.message_layers)])
        self.density_encoder = mlp(2*c.width+8, c.width, c.width)
        self.density_head = nn.Linear(c.width, 2)
        self.ray_encoder = mlp(3*c.ray_samples+4, c.width, c.width)
        self.base_projection = nn.Linear(base.config.width, 16)
        self.ray_decoder = mlp(2*c.width+16+7, c.width, c.width)
        self.ray_head = nn.Linear(c.width, 2)
        for head in (self.ray_head, self.density_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def encode_surface(self, points, normals, areas):
        c = self.config
        if points.ndim != 3 or points.shape[-1] != 3 or normals.shape != points.shape:
            raise ValueError("Expected points/normals (B,P,3)")
        if areas.shape != points.shape[:2] or (areas <= 0).any():
            raise ValueError("Expected positive area weights (B,P)")
        if not all(torch.isfinite(x).all() for x in (points, normals, areas)):
            raise ValueError("Nonfinite surface")
        if not torch.allclose(normals.norm(dim=-1), torch.ones_like(areas), atol=1e-3):
            raise ValueError("Expected unit outward normals")
        b, p, _ = points.shape
        if p < 2:
            raise ValueError("Surface graph requires at least two points")
        weights = areas / areas.sum(-1, keepdim=True)
        center = (points*weights[..., None]).sum(1, keepdim=True)
        feat = torch.cat([(points-center)/c.coordinate_scale_m, normals,
                          points[..., 2:3]/c.coordinate_scale_m,
                          (areas/c.coordinate_scale_m**2)[..., None]], -1)
        token = self.point_encoder(feat)
        distances = torch.cdist(points, points)
        distances = distances.masked_fill(torch.eye(p, device=points.device, dtype=torch.bool)[None], float("inf"))
        index = distances.topk(min(c.neighbors, p-1), largest=False).indices
        batch = torch.arange(b, device=points.device)[:, None, None]
        neighbor_points, neighbor_normals = points[batch, index], normals[batch, index]
        offset = neighbor_points-points[:, :, None]
        edge = torch.cat([offset/c.coordinate_scale_m,
                          neighbor_normals-normals[:, :, None],
                          (neighbor_normals*normals[:, :, None]).sum(-1, keepdim=True),
                          offset.norm(dim=-1, keepdim=True)/(2*torch.pi/self.base.wave_number)], -1)
        neighbor_area = areas[batch, index]
        neighbor_weight = neighbor_area/neighbor_area.sum(-1, keepdim=True)
        for message, update in zip(self.messages, self.updates):
            neighbors = token[batch, index]
            own = token[:, :, None].expand_as(neighbors)
            aggregate = (message(torch.cat([own, neighbors, edge], -1))*neighbor_weight[..., None]).sum(-2)
            token = token + update(torch.cat([token, aggregate], -1))
        global_token = (token*weights[..., None]).sum(1)
        return token, global_token

    def surface_density(self, points, normals, token, global_token):
        """Learned total boundary-pressure surrogate (B,P,E), unit 1/m."""
        outputs = []
        c, k = self.config, self.base.wave_number
        for start in range(0, len(self.base.centers_m), c.emitter_chunk):
            centers = self.base.centers_m[start:start+c.emitter_chunk]
            delta = points[:, :, None]-centers
            r = delta.norm(dim=-1).clamp_min(c.distance_floor_m)
            direction = delta/r[..., None]
            cosine = (direction*normals[:, :, None]).sum(-1)
            features = torch.cat([
                token[:, :, None].expand(-1, -1, len(centers), -1),
                global_token[:, None, None].expand(-1, points.shape[1], len(centers), -1),
                direction, (r/c.coordinate_scale_m)[..., None],
                cosine[..., None], direction[..., 2:3],
                torch.sin(k*r)[..., None], torch.cos(k*r)[..., None]], -1)
            envelope = torch.view_as_complex(self.density_head(self.density_encoder(features)).contiguous())
            carrier = torch.polar(1/r, k*r)
            outputs.append(envelope*carrier*self.base.amplitudes[start:start+len(centers)])
        return torch.cat(outputs, -1)

    def ray_features(self, sdf, distance):
        wavelength = 2*torch.pi/self.base.wave_number
        t = (torch.arange(self.config.ray_samples, device=sdf.device, dtype=sdf.dtype)+.5)/self.config.ray_samples
        occupancy = torch.sigmoid(-sdf/(wavelength/4))
        fresnel = torch.sqrt(wavelength*distance[..., None]*t*(1-t)).clamp_min(wavelength/10)
        features = torch.stack([torch.tanh(sdf/wavelength), occupancy,
                                torch.tanh(sdf/fresnel)], -1).flatten(-2)
        summary = torch.stack([occupancy.mean(-1)*distance/wavelength,
                               torch.tanh(sdf.min(-1).values/wavelength),
                               (occupancy*t).sum(-1)/occupancy.sum(-1).clamp_min(1e-6),
                               distance/self.config.coordinate_scale_m], -1)
        return self.ray_encoder(torch.cat([features, summary], -1))

    def forward(self, targets, points=None, normals=None, areas=None, *,
                path_sdf_m=None, sdf_sampler=None, has_hand=True):
        """targets (B,T,3); surface (B,P,3)/(B,P); SDF (B,T,E,S).

        Supply either cached path_sdf_m or differentiable sdf_sampler(ray_points).
        Cached SDF does not carry target/mesh derivatives through ray features.
        """
        if targets.ndim != 3 or targets.shape[-1] != 3:
            raise ValueError("Expected targets (B,T,3)")
        h0, latent = self.base(targets, return_latent=True)
        if isinstance(has_hand, bool) and not has_hand:
            zero = torch.zeros_like(h0)
            return {"response": h0, "base_response": h0, "surface_delta": zero,
                    "ray_delta": zero, "phase": -torch.angle(h0)}
        if any(x is None for x in (points, normals, areas)):
            raise ValueError("Hand surface points, normals and areas are required")
        if points.shape[0] != targets.shape[0]:
            raise ValueError("Surface and target batch sizes differ")
        if (path_sdf_m is None) == (sdf_sampler is None):
            raise ValueError("Provide exactly one SDF source")
        if sdf_sampler is not None:
            rays = ray_sample_points(targets, self.base.centers_m, self.config.ray_samples)
            path_sdf_m = sdf_sampler(rays)
        if path_sdf_m.shape != (*h0.shape, self.config.ray_samples) or not torch.isfinite(path_sdf_m).all():
            raise ValueError("Invalid path SDF, expected (B,T,E,S)")
        token, global_token = self.encode_surface(points, normals, areas)
        density = self.surface_density(points, normals, token, global_token)
        weighted_density = density*areas[..., None]
        pieces = []
        for start in range(0, targets.shape[1], self.config.target_chunk):
            kernel = normal_green_kernel(targets[:, start:start+self.config.target_chunk],
                                         points, normals, self.base.wave_number,
                                         self.config.distance_floor_m)
            pieces.append(kernel @ weighted_density)
        surface_delta = torch.cat(pieces, 1)
        delta = targets[:, :, None]-self.base.centers_m
        r = delta.norm(dim=-1).clamp_min(self.config.distance_floor_m)
        relative_target = targets-(points*areas[..., None]).sum(1)[:, None]/areas.sum(1)[:, None, None]
        spatial = torch.cat([delta/r[..., None],
                             (relative_target/self.config.coordinate_scale_m)[:, :, None].expand(*r.shape, 3),
                             (r/self.config.coordinate_scale_m)[..., None]], -1)
        features = torch.cat([self.ray_features(path_sdf_m, r),
                              global_token[:, None, None].expand(*r.shape, -1),
                              self.base_projection(latent), spatial], -1)
        envelope = torch.view_as_complex(self.ray_head(self.ray_decoder(features)).contiguous())
        ray_delta = envelope*torch.polar(1/r, self.base.wave_number*r)*self.base.amplitudes
        mask = torch.as_tensor(has_hand, device=targets.device, dtype=targets.dtype)
        if mask.ndim == 1:
            mask = mask[:, None, None]
        ray_delta, surface_delta = ray_delta*mask, surface_delta*mask
        response = h0+ray_delta+surface_delta
        return {"response": response, "base_response": h0, "surface_delta": surface_delta,
                "ray_delta": ray_delta, "phase": -torch.angle(response)}

    def metadata(self):
        return {"architecture": "surface_ray_v3", "surface_config": asdict(self.config),
                "base_metadata": self.base.checkpoint_metadata()}


def load_surface_hand_checkpoint(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=False)
    if saved.get("architecture") != "surface_ray_v3":
        raise ValueError("Not a surface_ray_v3 checkpoint")
    meta = saved["base_metadata"]
    base = NoHandResponseSurrogate(meta["centers_m"], meta["wave_number"],
                                    meta["amplitudes"], NoHandConfig(**meta["config"]))
    model = SurfaceHandSurrogate(base, SurfaceHandConfig(**saved["surface_config"])).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()
