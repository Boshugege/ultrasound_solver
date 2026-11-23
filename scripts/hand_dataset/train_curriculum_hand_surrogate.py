"""Pretrain the original emitter_v2 residual on no-hand labels, then fine-tune."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/algorithm/training"))
from curriculum_hand_surrogate import (
    EmitterConditionedAdditiveResidualBEMSurrogate,
    EmitterConditionedSurrogateConfig,
)


def audit_splits(dataset, physical):
    """Experiment-local audit; open only identity metadata on old test files."""
    groups, report = {}, {}
    for split in ("train", "validation", "test_id"):
        files = sorted((dataset / "samples" / split).glob("*.npz"))
        if not files:
            raise ValueError(f"Empty split: {split}")
        identities = {key: set() for key in ("shapes", "articulations", "poses")}
        for path in files:
            with np.load(path, allow_pickle=False) as sample:
                if str(sample["split"]) != split or str(sample["teacher_backend"]) != "focus_session":
                    raise ValueError(f"Incompatible identity/teacher: {path}")
                for key, field in (("shapes", "shape_source_index"),
                                   ("articulations", "articulation_index"),
                                   ("poses", "pose_source_index")):
                    identities[key].add(int(sample[field]))
                geometry_id = int(sample["geometry_id"])
            scene_path = dataset / "geometry" / f"{geometry_id:06d}" / "scene.yaml"
            scene = yaml.safe_load(scene_path.read_text(encoding="utf-8"))
            specs = scene["transducer_specs"]
            k = 2*np.pi*specs["frequency"]/scene["physics"]["sound_speed"]
            boundary = {"-x": "open", "+x": "open", "-y": "open",
                        "+y": "open", "-z": "reflecting", "+z": "open"}
            if (abs(k-physical.wave_number) > 1e-8 or specs["diameter"] != .0098
                    or scene["boundary_conditions"] != boundary):
                raise ValueError(f"Incompatible physics: {scene_path}")
        groups[split] = identities
        report[split] = {
            "geometries": len(files), "shape_count": len(identities["shapes"]),
            "articulations": len(identities["articulations"]), "pose_count": len(identities["poses"]),
            "files": [str(p.relative_to(dataset)) for p in files],
        }
    overlaps = {}
    for a, b in (("train", "validation"), ("train", "test_id"), ("validation", "test_id")):
        overlaps[f"{a}:{b}"] = {key: sorted(groups[a][key] & groups[b][key]) for key in groups[a]}
        if overlaps[f"{a}:{b}"]["shapes"] or overlaps[f"{a}:{b}"]["articulations"]:
            raise ValueError("Shape/articulation leakage")
    report["overlaps"] = overlaps
    return report


def load_split(dataset, split, device):
    """Local label reader, independent of every other experiment's trainer."""
    files = sorted((dataset / "samples" / split).glob("*.npz"))
    if not files:
        raise ValueError(f"Empty split: {split}")
    geometry, root, targets, response = [], [], [], []
    for path in files:
        with np.load(path, allow_pickle=False) as sample:
            geometry.append(np.concatenate([sample["shape_beta"], sample["hand_pose"],
                                            sample["root_rotation"]]))
            root.append(sample["root_translation_m"])
            targets.append(sample["target_world_m"])
            response.append(sample["response_real"]+1j*sample["response_imag"])
    arrays = [np.stack(x) for x in (geometry, root, targets, response)]
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError(f"Nonfinite labels: {split}")
    return dict(zip(("geometry", "root", "targets", "response"),
                    [torch.from_numpy(x).to(device) for x in arrays]))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def state_hash(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_no_hand(path, device):
    with np.load(path, allow_pickle=False) as source:
        targets = source["target_world_m"].astype(np.float32)
        response = source["response"].astype(np.complex64)
    if (targets.ndim != 2 or targets.shape[-1] != 3 or not len(targets)
            or response.ndim != 2 or len(response) != len(targets)
            or not np.isfinite(targets).all() or not np.isfinite(response).all()):
        raise ValueError(f"Invalid no-hand labels: {path}")
    n = len(targets)
    return {
        "targets": torch.from_numpy(targets).to(device)[:, None],
        "response": torch.from_numpy(response).to(device)[:, None],
        "geometry": torch.zeros(n, 58, device=device),
        "root": torch.zeros(n, 3, device=device),
        "has_hand": False,
    }


def predict(model, x, geometry, root, has_hand):
    return model(
        geometry[..., :10], geometry[..., 10:55], geometry[..., 55:58],
        root, x, has_hand=has_hand)["response"]


def nmse(pred, truth):
    return (pred-truth).abs().square().sum(-1) / truth.abs().square().sum(-1).clamp_min(1e-12)


@torch.no_grad()
def evaluate(model, data, targets_per_scene=16, max_scenes=0):
    model.eval()
    rows = []
    n = len(data["targets"])
    if max_scenes:
        n = min(n, max_scenes)
    for start in range(0, n, 1 if data["has_hand"] else 16):
        stop = min(n, start+(1 if data["has_hand"] else 16))
        count = min(targets_per_scene, data["targets"].shape[1])
        indices = torch.linspace(0, data["targets"].shape[1]-1, count,
                                 device=data["targets"].device).long()
        x, truth = data["targets"][start:stop][:, indices], data["response"][start:stop][:, indices]
        pred = predict(model, x, data["geometry"][start:stop],
                       data["root"][start:stop], data["has_hand"])
        magnitude = truth.abs()
        phasor = pred.conj()/pred.abs().clamp_min(1e-8)
        eta = (truth*phasor).sum(-1).abs().square()/magnitude.sum(-1).square().clamp_min(1e-12)
        amplitude = ((pred.abs()-magnitude).square().sum(-1) /
                     magnitude.square().sum(-1).clamp_min(1e-12)).sqrt()
        phase = (torch.angle(pred*truth.conj()).abs()*magnitude).sum(-1) / magnitude.sum(-1).clamp_min(1e-12)
        rows.append(torch.stack((nmse(pred, truth), eta, amplitude,
                                 phase*180/math.pi), -1).reshape(-1, 4).cpu())
    matrix = torch.cat(rows).numpy()
    return {
        "nmse": float(matrix[:, 0].mean()), "eta_mean": float(matrix[:, 1].mean()),
        "eta_p05": float(np.quantile(matrix[:, 1], .05)),
        "eta_min": float(matrix[:, 1].min()),
        "amplitude_nrmse": float(matrix[:, 2].mean()),
        "weighted_phase_mae_deg": float(matrix[:, 3].mean()),
        "targets": len(matrix), "scenes": n,
    }


def initialize_stage(model, checkpoint, lr, weight_decay):
    """Load weights only: fine-tuning has a fresh optimizer and epoch counter."""
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location=model.emitter_centers_m.device,
                           weights_only=False)
        if saved.get("architecture") != "emitter_v2":
            raise ValueError("Expected original emitter_v2 checkpoint")
        model.load_state_dict(saved["model_state_dict"], strict=True)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def save_checkpoint(path, model, optimizer, scheduler, generator, epoch,
                    updates, stage, result, args, best_score, stale):
    temporary = path.with_suffix(".tmp.pt")
    torch.save({
        "architecture": "emitter_v2", "condition_schema": "explicit_presence_v1",
        "model_config": vars(model.config), "model_state_dict": model.state_dict(),
        "wave_number": model.wave_number, "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "generator_state": generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "epoch": epoch, "updates": updates, "stage": stage,
        "metrics": result, "args": vars(args), "best_score": best_score, "stale": stale,
    }, temporary)
    temporary.replace(path)


def train_stage(model, training, validation, no_hand_validation, output, stage,
                epochs, lr, args, checkpoint=None):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        model.load_state_dict(torch.load(output / "best.pt", map_location=args.device,
                                        weights_only=False)["model_state_dict"])
        return json.loads((output / "summary.json").read_text())
    optimizer = initialize_stage(model, checkpoint, lr, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=.5, patience=4, threshold=.002, min_lr=3e-6)
    generator = torch.Generator(device=args.device).manual_seed(
        args.seed + (1 if training["has_hand"] else 0))
    started = time.perf_counter()
    latest = output / "latest.pt"
    start_epoch, updates, stale = 1, 0, 0
    if latest.exists():
        saved = torch.load(latest, map_location=args.device, weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        generator.set_state(saved["generator_state"].cpu())
        torch.set_rng_state(saved["torch_rng_state"].cpu())
        if saved["cuda_rng_state"]:
            torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda_rng_state"]])
        start_epoch, updates = saved["epoch"]+1, saved["updates"]
        best_score, stale = saved["best_score"], saved["stale"]
        initial = json.loads((output / "initial.json").read_text())
        write_json(output / "resume.json", {
            "checkpoint": str(latest), "epoch": saved["epoch"], "updates": updates,
            "state_sha256": state_hash(model), "pid": os.getpid(),
            "model_module": "curriculum_hand_surrogate",
        })
    else:
        initial = evaluate(model, validation, max_scenes=args.max_validation_scenes)
        initial["state_sha256"] = state_hash(model)
        if checkpoint is not None:
            expected = torch.load(checkpoint, map_location=args.device,
                                  weights_only=False)["model_state_dict"]
            if not all(torch.equal(value, expected[key])
                       for key, value in model.state_dict().items()):
                raise RuntimeError("Pretrained weights changed before fine-tuning")
        write_json(output / "initial.json", initial)
        best_score = initial["nmse"]
        save_checkpoint(output / "best.pt", model, optimizer, scheduler, generator,
                        0, 0, stage, initial, args, best_score, 0)
    print(json.dumps({"stage": stage, "resume_epoch": start_epoch-1,
                      "updates": updates, "initial": initial}, ensure_ascii=False), flush=True)
    reason = "epoch_budget"
    last_epoch = start_epoch-1
    for epoch in range(start_epoch, epochs+1):
        model.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            batch_size = args.scene_batch if training["has_hand"] else args.no_hand_batch
            scenes = torch.randint(len(training["targets"]), (batch_size,),
                                   generator=generator, device=args.device)
            count = args.targets_per_scene if training["has_hand"] else 1
            indices = torch.randint(training["targets"].shape[1], (batch_size, count),
                                    generator=generator, device=args.device)
            x = training["targets"][scenes[:, None], indices]
            truth = training["response"][scenes[:, None], indices]
            pred = predict(model, x, training["geometry"][scenes],
                           training["root"][scenes], training["has_hand"])
            loss = nmse(pred, truth).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {stage}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            losses.append(float(loss.detach()))
            if updates == 1:
                evidence = {
                    "stage": stage, "loss": losses[-1], "gradient_norm": float(grad),
                    "geometry_has_gradient": any(p.grad is not None for p in model.geometry_encoder.parameters()),
                    "coordinate_has_gradient": any(p.grad is not None for p in model.coordinate_encoder.parameters()),
                    "decoder_has_gradient": any(p.grad is not None for p in model.residual_decoder.parameters()),
                }
                write_json(output / "first_update.json", evidence)
                print(json.dumps({"first_update": evidence}), flush=True)
        last_epoch = epoch
        record = {"stage": stage, "epoch": epoch, "updates": updates,
                  "train_nmse": float(np.mean(losses)),
                  "seconds": round(time.perf_counter()-started, 2)}
        if epoch == 1 or epoch % args.validate_every == 0 or epoch == epochs:
            result = evaluate(model, validation, max_scenes=args.max_validation_scenes)
            record["validation"] = result
            if training["has_hand"]:
                record["no_hand_validation"] = evaluate(model, no_hand_validation)
            scheduler.step(result["nmse"])
            improved = result["nmse"] < best_score*(1-.002)
            stale = 0 if improved else stale+1
            if result["nmse"] < best_score:
                best_score = result["nmse"]
                save_checkpoint(output / "best.pt", model, optimizer, scheduler, generator,
                                epoch, updates, stage, result, args, best_score, stale)
            if epoch >= args.min_epochs and stale >= args.patience:
                reason = "validation_plateau"
        save_checkpoint(latest, model, optimizer, scheduler, generator, epoch,
                        updates, stage, record, args, best_score, stale)
        record["lr"] = optimizer.param_groups[0]["lr"]
        with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record)+"\n")
        write_json(output.parent / "status.json",
                   {"pid": os.getpid(), "state": "training", **record})
        print(json.dumps(record), flush=True)
        if reason == "validation_plateau":
            break
    chosen = torch.load(output / "best.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(chosen["model_state_dict"])
    summary = {
        "stage": stage, "best_epoch": chosen["epoch"], "stop_epoch": last_epoch,
        "updates": updates, "stop_reason": reason,
        "validation": evaluate(model, validation, max_scenes=args.max_validation_scenes),
        "no_hand_validation": evaluate(model, no_hand_validation),
        "state_sha256": state_hash(model), "seconds_this_invocation": time.perf_counter()-started,
        "parameters_frozen": False,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps({"completed_stage": summary}), flush=True)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--hand-dataset", type=Path, default=ROOT/"outputs/hand_phase_surrogate_bem_trajectory_v1")
    parser.add_argument("--no-hand-dataset", type=Path, default=ROOT/"outputs/no_hand_dataset_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/hand_residual_curriculum_v1")
    parser.add_argument("--no-hand-epochs", type=int, default=200)
    parser.add_argument("--hand-epochs", type=int, default=200)
    parser.add_argument("--steps-per-epoch", type=int, default=64)
    parser.add_argument("--scene-batch", type=int, default=8)
    parser.add_argument("--no-hand-batch", type=int, default=32)
    parser.add_argument("--targets-per-scene", type=int, default=4)
    parser.add_argument("--no-hand-lr", type=float, default=2e-4)
    parser.add_argument("--hand-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validate-every", type=int, default=5)
    parser.add_argument("--min-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-control", action="store_true")
    parser.add_argument("--max-validation-scenes", type=int, default=0,
                        help="Development smoke only; zero validates every hand scene.")
    return parser.parse_args()


def main(args=None):
    args = parse_args() if args is None else args
    positive = (args.no_hand_epochs, args.hand_epochs, args.steps_per_epoch,
                args.scene_batch, args.no_hand_batch, args.targets_per_scene, args.validate_every,
                args.min_epochs, args.patience, args.no_hand_lr, args.hand_lr)
    if min(positive) <= 0 or args.max_validation_scenes < 0:
        raise ValueError("Training budgets and rates must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "run_config.json"
    protocol = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if config_path.exists() and json.loads(config_path.read_text())["args"] != protocol:
        raise ValueError("Existing output has another protocol; choose a new directory")
    write_json(args.output_dir/"status.json",
               {"pid": os.getpid(), "state": "starting", "started_unix_s": time.time()})
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    config = EmitterConditionedSurrogateConfig()
    with np.load(args.hand_dataset/"array_metadata.npz") as source:
        centers, gains = source["centers_m"].astype(np.float32), source["amplitudes"].astype(np.float32)
    manifest = json.loads((args.no_hand_dataset/"dataset.json").read_text())
    with np.load(args.no_hand_dataset/"array_metadata.npz") as source:
        if not np.allclose(centers, source["centers_m"], atol=1e-8, rtol=0):
            raise ValueError("Array centers differ between stages")
        if not np.array_equal(gains, source["amplitudes"].astype(np.float32)):
            raise ValueError("Fixed gains differ between stages")
    k = 2*math.pi*manifest["frequency_hz"]/manifest["sound_speed"]
    if manifest["diameter_m"] != .0098 or manifest["planes"] != [[2, 0.0]]:
        raise ValueError("Expected the shared 9.8mm aperture and z=0 baffle")
    if len(centers) != config.num_emitters:
        raise ValueError("Expected the original 256-emitter architecture")
    def make_model():
        torch.manual_seed(args.seed)
        return EmitterConditionedAdditiveResidualBEMSurrogate(
            torch.from_numpy(centers), k, torch.from_numpy(gains), config).to(args.device)
    model = make_model()
    write_json(config_path, {
        "args": protocol, "model_config": vars(config),
        "parameters": sum(p.numel() for p in model.parameters()),
        "architecture": "emitter_v2", "response": "H_point + same residual network",
        "condition": "zero geometry latent and canonical root; residual stays active",
        "loss": "mean per-target complex NMSE in both stages and control",
        "point_carrier": "gain * exp(ikr) / (4*pi*r), unchanged",
        "selection": "lowest validation NMSE; eta reported separately",
        "test_responses_read": False, "no_hand_replay": False,
        "model_module": "curriculum_hand_surrogate",
        "data_helpers": "local functions; no imports from other trainers",
    })
    print("Auditing physical parameters and split identities...", flush=True)
    audit = audit_splits(args.hand_dataset, SimpleNamespace(wave_number=k))
    write_json(args.output_dir/"dataset_audit.json", audit)
    print("Loading training and validation labels only...", flush=True)
    no_hand = {split: load_no_hand(args.no_hand_dataset/f"{split}.npz", args.device)
               for split in ("train", "validation")}
    hand = {split: load_split(args.hand_dataset, split, args.device)
            for split in ("train", "validation")}
    for data in hand.values():
        data["has_hand"] = True
    for data in (*hand.values(), *no_hand.values()):
        if data["response"].shape[-1] != len(centers):
            raise ValueError("Response emitter count differs from array")
    pretrain = train_stage(model, no_hand["train"], no_hand["validation"],
                          no_hand["validation"], args.output_dir/"no_hand", "no_hand",
                          args.no_hand_epochs, args.no_hand_lr, args)
    fine_tune = train_stage(model, hand["train"], hand["validation"],
                           no_hand["validation"], args.output_dir/"hand", "hand",
                           args.hand_epochs, args.hand_lr, args,
                           checkpoint=args.output_dir/"no_hand/best.pt")
    hand_initial = json.loads((args.output_dir/"hand/initial.json").read_text())
    transition = {"pretrain_sha256": pretrain["state_sha256"],
                  "hand_initial_sha256": hand_initial["state_sha256"],
                  "identical": pretrain["state_sha256"] == hand_initial["state_sha256"]}
    if not transition["identical"]:
        raise RuntimeError("Stage transition changed pretrained weights")
    write_json(args.output_dir/"transition.json", transition)
    results = {"no_hand": pretrain, "hand": fine_tune,
               "evaluation_kind": "development_validation; previously inspected test not re-evaluated"}
    if args.run_control:
        control = train_stage(make_model(), hand["train"], hand["validation"],
                              no_hand["validation"], args.output_dir/"control", "control",
                              args.hand_epochs, args.hand_lr, args)
        results["control"] = control
        results["eta_gain_percentage_points"] = 100*(
            fine_tune["validation"]["eta_mean"]-control["validation"]["eta_mean"])
        results["comparison_note"] = (
            "Same hand data, batch sequence, loss, LR and maximum steps; early stopping "
            "may differ. Curriculum additionally pays the recorded no-hand budget.")
    write_json(args.output_dir/"results.json", results)
    write_json(args.output_dir/"status.json",
               {"pid": os.getpid(), "state": "completed", "results": results})


if __name__ == "__main__":
    cli_args = parse_args()
    try:
        main(cli_args)
    except Exception as exc:
        # Keep the native traceback and expose a failure to status readers.
        cli_args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(cli_args.output_dir/"status.json",
                   {"pid": os.getpid(), "state": "failed",
                    "error": f"{type(exc).__name__}: {exc}"})
        raise
