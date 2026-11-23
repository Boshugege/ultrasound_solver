"""Compare two hand surrogate label datasets on matched geometries.

The intended use is teacher-quality A/B testing:

    A: MANO native mesh labels, remesh=False
    B: remeshed labels, e.g. lambda/4 BEM surface elements

For each matched target response row, this script reports complex response
error and phase-only focusing efficiency measured against dataset B.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


SPLITS = ("train", "validation", "test_id", "test_ood")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", required=True, help="Dataset A directory")
    parser.add_argument("--candidate-dir", required=True, help="Dataset B directory")
    parser.add_argument("--output-json", default="", help="Optional metrics JSON output path")
    return parser.parse_args()


def _sample_files(dataset_dir: Path) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for split in SPLITS:
        sample_dir = dataset_dir / "samples" / split
        if not sample_dir.is_dir():
            continue
        for path in sample_dir.glob("geometry_*.npz"):
            geometry_id = int(path.stem.split("_")[-1])
            result[geometry_id] = path
    return result


def _complex_response(data: np.lib.npyio.NpzFile) -> np.ndarray:
    return np.asarray(data["response_real"], dtype=np.float64) + 1j * np.asarray(
        data["response_imag"], dtype=np.float64
    )


def _circular_phase_error(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    error = np.angle(a) - np.angle(b)
    return np.abs(np.arctan2(np.sin(error), np.cos(error)))


def _focus_amplitude(response: np.ndarray, phases: np.ndarray) -> np.ndarray:
    weights = np.exp(1j * phases)
    return np.abs(np.sum(response * weights, axis=-1))


def _summarize(values: list[float] | np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p10": float("nan"),
            "p90": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p10": float(np.quantile(array, 0.10)),
        "p90": float(np.quantile(array, 0.90)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def compare(baseline_dir: Path, candidate_dir: Path) -> dict:
    baseline_files = _sample_files(baseline_dir)
    candidate_files = _sample_files(candidate_dir)
    matched_ids = sorted(set(baseline_files) & set(candidate_files))
    if not matched_ids:
        raise FileNotFoundError("No matched geometry_*.npz files found between datasets")

    per_geometry: list[dict] = []
    all_nmse: list[float] = []
    all_phase_mae: list[float] = []
    all_candidate_efficiency: list[float] = []
    all_baseline_on_candidate_efficiency: list[float] = []
    all_efficiency_ratio: list[float] = []
    all_bem_elements_baseline: list[int] = []
    all_bem_elements_candidate: list[int] = []

    for geometry_id in matched_ids:
        with np.load(baseline_files[geometry_id], allow_pickle=False) as base_data, np.load(
            candidate_files[geometry_id], allow_pickle=False
        ) as candidate_data:
            base_h = _complex_response(base_data)
            candidate_h = _complex_response(candidate_data)
            if base_h.shape != candidate_h.shape:
                raise ValueError(
                    f"Geometry {geometry_id} response shapes differ: {base_h.shape} vs {candidate_h.shape}"
                )
            if not np.allclose(base_data["target_world_m"], candidate_data["target_world_m"], atol=1.0e-8):
                raise ValueError(f"Geometry {geometry_id} target coordinates differ")

            error = base_h - candidate_h
            nmse_rows = np.sum(np.abs(error) ** 2, axis=-1) / np.maximum(
                np.sum(np.abs(candidate_h) ** 2, axis=-1), 1.0e-12
            )
            phase_mae_rows = np.mean(_circular_phase_error(base_h, candidate_h), axis=-1)

            candidate_phase = -np.angle(candidate_h)
            baseline_phase = -np.angle(base_h)
            candidate_opt = np.sum(np.abs(candidate_h), axis=-1)
            candidate_focus = _focus_amplitude(candidate_h, candidate_phase)
            baseline_on_candidate_focus = _focus_amplitude(candidate_h, baseline_phase)
            candidate_efficiency = candidate_focus / np.maximum(candidate_opt, 1.0e-12)
            baseline_on_candidate_efficiency = baseline_on_candidate_focus / np.maximum(candidate_opt, 1.0e-12)
            efficiency_ratio = baseline_on_candidate_focus / np.maximum(candidate_focus, 1.0e-12)

            all_nmse.extend(nmse_rows.tolist())
            all_phase_mae.extend(phase_mae_rows.tolist())
            all_candidate_efficiency.extend(candidate_efficiency.tolist())
            all_baseline_on_candidate_efficiency.extend(baseline_on_candidate_efficiency.tolist())
            all_efficiency_ratio.extend(efficiency_ratio.tolist())
            all_bem_elements_baseline.append(int(base_data.get("bem_elements", -1)))
            all_bem_elements_candidate.append(int(candidate_data.get("bem_elements", -1)))

            per_geometry.append(
                {
                    "geometry_id": int(geometry_id),
                    "targets": int(base_h.shape[0]),
                    "baseline_bem_elements": int(base_data.get("bem_elements", -1)),
                    "candidate_bem_elements": int(candidate_data.get("bem_elements", -1)),
                    "complex_nmse_median": float(np.median(nmse_rows)),
                    "phase_mae_rad_median": float(np.median(phase_mae_rows)),
                    "baseline_on_candidate_efficiency_median": float(
                        np.median(baseline_on_candidate_efficiency)
                    ),
                    "efficiency_ratio_median": float(np.median(efficiency_ratio)),
                }
            )

    return {
        "baseline_dir": str(baseline_dir),
        "candidate_dir": str(candidate_dir),
        "matched_geometries": len(matched_ids),
        "matched_targets": int(len(all_nmse)),
        "baseline_bem_elements": _summarize(all_bem_elements_baseline),
        "candidate_bem_elements": _summarize(all_bem_elements_candidate),
        "complex_nmse_baseline_vs_candidate": _summarize(all_nmse),
        "phase_mae_rad_baseline_vs_candidate": _summarize(all_phase_mae),
        "candidate_self_phase_efficiency": _summarize(all_candidate_efficiency),
        "baseline_phase_on_candidate_efficiency": _summarize(all_baseline_on_candidate_efficiency),
        "baseline_to_candidate_focus_ratio": _summarize(all_efficiency_ratio),
        "per_geometry": per_geometry,
    }


def main() -> None:
    args = parse_args()
    metrics = compare(Path(args.baseline_dir).resolve(), Path(args.candidate_dir).resolve())
    text = json.dumps(metrics, indent=2, sort_keys=True)
    print(text)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
