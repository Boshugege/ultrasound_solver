"""Train/monitor Surface-Ray v3, preserving H0 and isolating test data."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from algorithm.training.no_hand_surrogate import load_no_hand_checkpoint
from algorithm.training.surface_hand_surrogate import (
    SurfaceHandConfig, SurfaceHandSurrogate, load_surface_hand_checkpoint,
)
from surface_training_cache import CACHE_DEFAULT, SurfaceTrainingBank, source_signature
from train_staged_hand_surrogate import (
    audit_splits, check_physics, focus_efficiency, nmse, plot_history, save_json, sha256,
)


def monitor_indices(bank):
    groups = {}
    for i, articulation in enumerate(bank.articulations):
        groups.setdefault(articulation, []).append(i)
    # All held-out articulations, up to four rigid variants each, fixed forever.
    return [group[i] for group in groups.values()
            for i in np.linspace(0, len(group)-1, min(4, len(group)), dtype=int)]


@torch.no_grad()
def evaluate(model, bank, indices, target_count=16, baseline=False, save=None,
             surface_only=False, ray_only=False, drop_rays=False):
    model.eval()
    t = np.linspace(0, bank.data["targets"].shape[1]-1, target_count, dtype=int)
    rows = []
    for start in range(0, len(indices), 2):
        g = indices[start:start+2]
        x, y, surface = bank.batch(g, t)
        if baseline:
            p = model.base(x)
        else:
            sdf = bank.path_sdf(g, x, model.config.ray_samples)
            if drop_rays:
                sdf = torch.full_like(sdf, .1)
            output = model(x, *surface, path_sdf_m=sdf)
            p = output["response"]
            if surface_only:
                p = output["base_response"]+output["surface_delta"]
            elif ray_only:
                p = output["base_response"]+output["ray_delta"]
        mag = y.abs()
        eta = focus_efficiency(p, y)
        amp = ((p.abs()-mag).square().sum(-1)/mag.square().sum(-1)).sqrt()
        phase = (torch.angle(p*y.conj()).abs()*mag).sum(-1)/mag.sum(-1)*(180/torch.pi)
        rows.append(torch.stack([nmse(p, y), eta, amp, phase], -1).cpu().numpy())
    matrix = np.concatenate(rows)
    flat = matrix.reshape(-1, 4)
    result = {"nmse": float(flat[:, 0].mean()), "eta_mean": float(flat[:, 1].mean()),
              "eta_p05": float(np.quantile(flat[:, 1], .05)), "eta_min": float(flat[:, 1].min()),
              "amplitude_nrmse": float(flat[:, 2].mean()), "phase_mae_deg": float(flat[:, 3].mean()),
              "geometries": len(indices), "targets": len(flat)}
    if save:
        np.savez_compressed(save, geometry_ids=[bank.ids[g] for g in indices], target_indices=t, metrics=matrix)
    return result


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--dataset", default="outputs/hand_phase_surrogate_bem_trajectory_v1")
    p.add_argument("--cache", default=str(CACHE_DEFAULT))
    p.add_argument("--output-dir", default="outputs/surface_hand_v3_train")
    p.add_argument("--base", default="outputs/no_hand_train_v1/best.pt")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--steps-per-epoch", type=int, default=64)
    p.add_argument("--batch-geometries", type=int, default=2)
    p.add_argument("--targets-per-geometry", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--full-evaluate", action="store_true")
    p.add_argument("--skip-physics-audit", action="store_true",
                   help="Same-session smoke only; formal runs always audit all scenes")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dataset, cache, out = Path(args.dataset), Path(args.cache), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads((cache / "settings.json").read_text())
    cache_summary = json.loads((cache / "summary.json").read_text())
    if cache_summary["settings"] != settings:
        raise ValueError("Cache has not completed with the current configuration")
    if settings["signature"] != source_signature(dataset, ("train", "validation")):
        raise ValueError("Geometry/data changed since cache preparation")
    base = load_no_hand_checkpoint(args.base)
    check_physics(dataset, base)
    print("LOADING_CACHE_AND_LABELS (training/validation only)", flush=True)
    val = SurfaceTrainingBank(dataset, cache, "validation", device)
    monitor = monitor_indices(val)
    if args.full_evaluate:
        model = load_surface_hand_checkpoint(out / "best.pt", device)
        all_indices = list(range(len(val.ids)))
        result = {
            "scope": "development validation; test_id is not loaded",
            "full_validation": evaluate(model, val, all_indices, 128, save=out / "full_validation_metrics.npz"),
            "h0_baseline": evaluate(model, val, all_indices, 128, baseline=True,
                                    save=out / "full_validation_baseline.npz"),
            "branch_diagnostics_monitor": {
                "full": evaluate(model, val, monitor),
                "surface_only": evaluate(model, val, monitor, surface_only=True),
                "ray_only": evaluate(model, val, monitor, ray_only=True),
                "clear_ray_sdf": evaluate(model, val, monitor, drop_rays=True),
            },
        }
        result["quality_95_percent"] = result["full_validation"]["eta_mean"] >= .95
        result["improves_full_validation_focus"] = result["full_validation"]["eta_mean"] > result["h0_baseline"]["eta_mean"]
        save_json(out / "evaluation.json", result)
        print(json.dumps(result, indent=2), flush=True)
        return
    train = SurfaceTrainingBank(dataset, cache, "train", device)
    if not args.resume and (out / "latest.pt").exists():
        raise ValueError("Use --resume or choose a new run directory")
    if not args.resume and not args.skip_physics_audit:
        print("AUDITING_PHYSICS_AND_SPLITS", flush=True)
        save_json(out / "dataset_audit.json", audit_splits(dataset, base))
    model = SurfaceHandSurrogate(base).to(device)
    optimizer = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],
                                  lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=3,
                                                          threshold=.002, min_lr=3e-6)
    baseline = evaluate(model, val, monitor, baseline=True)
    start_epoch, best_epoch, stale, elapsed_before = 1, 0, 0, 0.
    best, significant = 1-baseline["eta_mean"], 1-baseline["eta_mean"]
    history = []
    if args.resume:
        latest = torch.load(out / "latest.pt", map_location=device, weights_only=False)
        old = json.loads((out / "run_config.json").read_text())
        for key in ("steps_per_epoch", "batch_geometries", "targets_per_geometry", "seed", "lr"):
            if old[key] != vars(args)[key]:
                raise ValueError(f"Resume parameter changed: {key}")
        if old["cache_settings"] != settings or old["base_sha256"] != sha256(Path(args.base)):
            raise ValueError("Resume H0 or cache differs")
        model.load_state_dict(latest["model"])
        optimizer.load_state_dict(latest["optimizer"])
        scheduler.load_state_dict(latest["scheduler"])
        start_epoch, best_epoch = latest["epoch"]+1, latest["best_epoch"]
        stale, significant, best = latest["stale"], latest["significant"], latest["best"]
        elapsed_before = latest["seconds"]
        torch.set_rng_state(latest["rng"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state_all([x.cpu() for x in latest["cuda_rng"]])
        history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
        if start_epoch > args.epochs:
            raise ValueError("--epochs must exceed the last completed epoch when resuming")
    else:
        cfg = vars(args) | {"cache_settings": settings, "base_sha256": sha256(Path(args.base)),
                           "train_geometries": len(train.ids), "validation_geometries": len(val.ids),
                           "monitor_geometry_ids": [val.ids[i] for i in monitor],
                           "monitor_targets_per_geometry": 16, "loss": "complex NMSE + (1-eta)",
                           "selection": "max monitor eta, with NMSE no worse than H0",
                           "stop_rule": "8 evaluations without >=0.2% improvement in (1-eta), after epoch 40",
                           "test_data_loaded": False, "device": device,
                           "trainable_parameters": sum(x.numel() for x in model.parameters() if x.requires_grad)}
        save_json(out / "run_config.json", cfg)
        save_json(out / "baseline_validation.json", baseline)
        torch.save(dict(model=model.state_dict(), epoch=0, validation=baseline, **model.metadata()), out / "best.pt")
    original_base = {k: v.clone() for k, v in model.base.state_dict().items()}
    print("BASELINE_MONITOR", json.dumps(baseline), flush=True)
    clock = time.perf_counter()
    stop = "epoch_budget"
    for epoch in range(start_epoch, args.epochs+1):
        model.train()
        model.base.eval()
        train_losses, train_focus = [], []
        grad_max = 0.
        for step in range(args.steps_per_epoch):
            g = torch.randint(len(train.ids), (args.batch_geometries,)).tolist()
            ti = torch.randint(train.data["targets"].shape[1], (len(g), args.targets_per_geometry))
            x, y, surface = train.batch(g, ti)
            sdf = train.path_sdf(g, x, model.config.ray_samples)
            pred = model(x, *surface, path_sdf_m=sdf)["response"]
            error, focus = nmse(pred, y).mean(), focus_efficiency(pred, y).mean()
            loss = error + 1-focus
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            grad_max = max(grad_max, float(grad))
            optimizer.step()
            train_losses.append(error.detach())
            train_focus.append(focus.detach())
        seconds = elapsed_before+time.perf_counter()-clock
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            validation = evaluate(model, val, monitor)
            score = 1-validation["eta_mean"]
            scheduler.step(score)
            eligible = validation["nmse"] <= baseline["nmse"]
            if eligible and score < best:
                best, best_epoch = score, epoch
                torch.save(dict(model=model.state_dict(), epoch=epoch, validation=validation, **model.metadata()),
                           out / "best.tmp.pt")
                (out / "best.tmp.pt").replace(out / "best.pt")
            if eligible and score < significant*.998:
                significant, stale = score, 0
            else:
                stale += 1
            row = {"epoch": epoch, "seconds": elapsed_before+time.perf_counter()-clock,
                   "train_nmse": float(torch.stack(train_losses).mean()),
                   "train_eta": float(torch.stack(train_focus).mean()), "validation": validation,
                   "gradient_norm_max_before_clip": grad_max, "lr": optimizer.param_groups[0]["lr"],
                   "peak_allocated_mb": torch.cuda.max_memory_allocated()/2**20 if device == "cuda" else None,
                   "best_epoch": best_epoch, "stale_evaluations": stale}
            history.append(row)
            with (out / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row)+"\n")
            print(json.dumps(row), flush=True)
            plot_history(out)
        save_json(out / "progress.json", {"epoch": epoch, "seconds": seconds, "best_epoch": best_epoch,
                                          "latest_validation": history[-1]["validation"] if history else None,
                                          "status": "running"})
        # Full resumable snapshot, not just inference weights.
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        epoch=epoch, best_epoch=best_epoch, stale=stale, significant=significant, best=best,
                        seconds=elapsed_before+time.perf_counter()-clock, rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device == "cuda" else [],
                        **model.metadata()), out / "latest.tmp.pt")
        (out / "latest.tmp.pt").replace(out / "latest.pt")
        if epoch >= 40 and stale >= 8:
            stop = "validation_plateau"
            break
    base_unchanged = all(torch.equal(v, original_base[k]) for k, v in model.base.state_dict().items())
    if not base_unchanged:
        raise RuntimeError("Frozen H0 changed")
    chosen = load_surface_hand_checkpoint(out / "best.pt", device)
    validation = evaluate(chosen, val, monitor)
    summary = {"best_epoch": best_epoch, "final_epoch": epoch, "stop_reason": stop,
               "seconds": elapsed_before+time.perf_counter()-clock, "validation": validation,
               "h0_baseline": baseline, "base_bitwise_unchanged": base_unchanged,
               "quality_95_percent": validation["eta_mean"] >= .95,
               "peak_allocated_mb": torch.cuda.max_memory_allocated()/2**20 if device == "cuda" else None}
    save_json(out / "training_summary.json", summary)
    save_json(out / "progress.json", summary | {"status": "completed"})
    print("TRAINING_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
