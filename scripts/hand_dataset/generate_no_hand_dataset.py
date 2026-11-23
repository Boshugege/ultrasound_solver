"""Generate exact aperture-quadrature labels; cross-check against FocusSession."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from algorithm.cuda_runtime_paths import add_cuda_dll_directories
add_cuda_dll_directories()
import cupy as cp
from algorithm.bem.realtime import FocusSession
from algorithm.physics.sinc_aperture import aperture_quadrature
from algorithm.config import SimulationConfig
from algorithm.physics.transducer_array import TransducerArray
from run_ok_hand_bem_demo import _build_config, _write_yaml

LO = np.array([.020, .020, .025])
HI = np.array([.160, .160, .145])
HOLD_LO = np.array([.075, .075, .070])
HOLD_HI = np.array([.105, .105, .100])


def in_holdout(x):
    return ((x >= HOLD_LO) & (x <= HOLD_HI)).all(axis=-1)


def sample(rng, n):
    parts = []
    while sum(len(p) for p in parts) < n:
        x = rng.uniform(LO, HI, (n, 3))
        parts.append(x[~in_holdout(x)])
    return np.concatenate(parts)[:n]


def make_teacher(centers, diameter, k, orders=(32, 128)):
    offsets, weights = aperture_quadrature(diameter, *orders)
    offsets = cp.asarray(offsets, dtype=cp.float64).ravel()
    weights = cp.asarray(weights, dtype=cp.float64)
    centers_gpu = cp.asarray(centers, dtype=cp.float64).ravel()
    # Each block computes one (target, emitter) integral. exp(ikR)/R already
    # contains the z=0 image factor and 2*pi aperture factor, exactly once.
    kernel = cp.RawKernel(r'''
    extern "C" __global__ void integrate(
        const double* targets, const double* centers, const double* offsets,
        const double* weights, const int E, const int Q, const double k,
        double2* out) {
      int pair = blockIdx.x, e = pair % E, t = pair / E, j = threadIdx.x;
      double re = 0., im = 0.;
      for (int q=j; q<Q; q+=blockDim.x) {
        double dx = targets[3*t] - centers[3*e] - offsets[3*q];
        double dy = targets[3*t+1] - centers[3*e+1] - offsets[3*q+1];
        double dz = targets[3*t+2] - centers[3*e+2] - offsets[3*q+2];
        double r = sqrt(dx*dx+dy*dy+dz*dz), s, c;
        sincos(k*r, &s, &c);
        re += weights[q]*c/r; im += weights[q]*s/r;
      }
      __shared__ double rr[128], ii[128];
      rr[j]=re; ii[j]=im; __syncthreads();
      for (int stride=64; stride>0; stride/=2) {
        if(j<stride){rr[j]+=rr[j+stride]; ii[j]+=ii[j+stride];}
        __syncthreads();
      }
      if(j==0) out[pair]=make_double2(rr[0],ii[0]);
    }''', "integrate")

    def evaluate(targets):
        out = cp.empty((len(targets), len(centers)), cp.complex128)
        kernel((out.size,), (128,), (cp.asarray(targets, dtype=cp.float64).ravel(),
               centers_gpu, offsets, weights, np.int32(len(centers)),
               np.int32(len(weights)), np.float64(k), out))
        return cp.asnumpy(out)
    return evaluate


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output-dir", default="outputs/no_hand_dataset_v1")
    parser.add_argument("--train", type=int, default=20000)
    parser.add_argument("--validation", type=int, default=2000)
    parser.add_argument("--test", type=int, default=2000)
    parser.add_argument("--spatial-test", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261122)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = vars(args).copy()
    settings.pop("output_dir")
    manifest = out / "dataset.json"
    if manifest.exists() and json.loads(manifest.read_text())["settings"] != settings:
        raise ValueError("Existing dataset settings differ")
    raw = _build_config(Path("unused"), np.zeros(3), np.array([.09, .09, .1]), out)
    raw["obstacles"] = []
    cfg = SimulationConfig.from_yaml(_write_yaml(raw, out / "scene.yaml"))
    array = TransducerArray(cfg)
    teacher = make_teacher(array.centers, cfg.specs.diameter, cfg.k0)
    rng = np.random.default_rng(args.seed)
    check = np.vstack([rng.uniform(LO, HI, (8, 3)), LO, HI])
    session = FocusSession(array.centers, cfg.specs.diameter, cfg.k0)
    session.set_surface(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))
    reference = np.stack([session.response_row(x) for x in check])
    batched = teacher(check)
    relative = np.linalg.norm(batched-reference) / np.linalg.norm(reference)
    fine = make_teacher(array.centers, cfg.specs.diameter, cfg.k0, (64, 256))(check)
    quadrature_error = np.linalg.norm(fine-batched) / np.linalg.norm(fine)
    print(f"FocusSession relative error={relative:.3e}; quadrature error={quadrature_error:.3e}", flush=True)
    if relative > 1e-9 or quadrature_error > 1e-5:
        raise RuntimeError("Teacher parity/convergence check failed")
    metadata = dict(settings=settings, schema_version=1, has_hand=False,
                    teacher="FocusSession empty surface, equivalent fused quadrature",
                    direct_orders=[32, 128], planes=[[2, 0.0]], frequency_hz=cfg.frequency,
                    sound_speed=cfg.physics.sound_speed, diameter_m=cfg.specs.diameter,
                    workspace_lo=LO.tolist(), workspace_hi=HI.tolist(),
                    holdout_lo=HOLD_LO.tolist(), holdout_hi=HOLD_HI.tolist(),
                    teacher_relative_error=float(relative), quadrature_relative_error=float(quadrature_error))
    manifest.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    np.savez(out / "array_metadata.npz", centers_m=array.centers, amplitudes=array.amplitudes,
             wave_number=cfg.k0, diameter_m=cfg.specs.diameter)
    for name, n in [("train", args.train), ("validation", args.validation),
                    ("test", args.test), ("spatial_test", args.spatial_test)]:
        targets = (rng.uniform(HOLD_LO, HOLD_HI, (n, 3)) if name == "spatial_test"
                   else sample(rng, n))
        path = out / f"{name}.npz"
        if path.exists():
            continue
        responses = []
        started = time.perf_counter()
        for start in range(0, n, 128):
            responses.append(teacher(targets[start:start+128]) * array.amplitudes)
            if start % 1024 == 0:
                print(f"{name}: {start}/{n}, {time.perf_counter()-started:.1f}s", flush=True)
        response = np.concatenate(responses).astype(np.complex64)
        if not np.isfinite(response).all():
            raise FloatingPointError("Non-finite teacher")
        temporary = out / f"{name}.tmp.npz"
        np.savez_compressed(temporary, target_world_m=targets.astype(np.float32), response=response)
        temporary.replace(path)
        print(f"{name}: saved {n} targets in {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
