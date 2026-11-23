"""Frozen-H0 hand scattering experiment, with isolated final test evaluation."""
import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from algorithm.training.no_hand_surrogate import load_no_hand_checkpoint
from algorithm.training.staged_hand_surrogate import (
    StagedHandConfig, StagedHandSurrogate, load_staged_hand_checkpoint,
)


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_physics(dataset, base):
    meta = np.load(dataset / "array_metadata.npz")
    if not np.allclose(meta["centers_m"], base.centers_m.cpu(), atol=1e-8, rtol=0):
        raise ValueError("Emitter positions differ from H0")
    if not np.array_equal(meta["amplitudes"], base.amplitudes.cpu().numpy()):
        raise ValueError("Fixed gains differ from H0")
    manifest = json.loads((dataset / "dataset.json").read_text())
    if manifest["teacher_backend"] != "focus_session":
        raise ValueError("Expected FocusSession labels")
    return manifest


def audit_splits(dataset, base):
    report, sets = {}, {}
    # Metadata only for all splits, no test responses/targets accessed here.
    for split in ("train", "validation", "test_id"):
        files = sorted((dataset / "samples" / split).glob("*.npz"))
        if not files:
            raise ValueError(f"No files for {split}")
        shapes, articulations, poses = set(), set(), set()
        for path in files:
            with np.load(path) as sample:
                if str(sample["split"]) != split:
                    raise ValueError(f"Incorrect split metadata: {path}")
                shapes.add(int(sample["shape_source_index"]))
                articulations.add(int(sample["articulation_index"]))
                poses.add(int(sample["pose_source_index"]))
                if str(sample["teacher_backend"]) != "focus_session":
                    raise ValueError(f"Mixed teacher backends: {path}")
                geometry_id = int(sample["geometry_id"])
            scene_path = dataset / "geometry" / f"{geometry_id:06d}" / "scene.yaml"
            scene = yaml.safe_load(scene_path.read_text(encoding="utf-8"))
            specs, physics = scene["transducer_specs"], scene["physics"]
            k = 2*np.pi*specs["frequency"]/physics["sound_speed"]
            if abs(k-base.wave_number) > 1e-8 or specs["diameter"] != .0098:
                raise ValueError(f"Incompatible frequency/diameter: {scene_path}")
            expected_bc = {"-x": "open", "+x": "open", "-y": "open",
                           "+y": "open", "-z": "reflecting", "+z": "open"}
            if scene["boundary_conditions"] != expected_bc:
                raise ValueError(f"Incompatible reflecting planes: {scene_path}")
        sets[split] = {"shapes": shapes, "articulations": articulations, "poses": poses}
        report[split] = {"geometries": len(files), "shape_count": len(shapes),
                         "articulations": len(articulations), "pose_count": len(poses),
                         "files": [str(p.relative_to(dataset)) for p in files]}
    overlaps = {}
    for a, b in (("train", "validation"), ("train", "test_id"), ("validation", "test_id")):
        overlaps[f"{a}:{b}"] = {key: sorted(sets[a][key] & sets[b][key]) for key in sets[a]}
        if overlaps[f"{a}:{b}"]["shapes"] or overlaps[f"{a}:{b}"]["articulations"]:
            raise ValueError("Shape/articulation leakage")
    report["overlaps"] = overlaps
    return report


def load_split(dataset, split, device):
    files = sorted((dataset / "samples" / split).glob("*.npz"))
    if not files:
        raise ValueError(f"Empty split {split}")
    geometry, root, targets, responses, ids, poses = [], [], [], [], [], []
    for path in files:
        with np.load(path) as x:
            geometry.append(np.concatenate([x["shape_beta"], x["hand_pose"], x["root_rotation"]]))
            root.append(x["root_translation_m"])
            targets.append(x["target_world_m"])
            responses.append(x["response_real"] + 1j*x["response_imag"])
            ids.append(int(x["geometry_id"]))
            poses.append(int(x["pose_source_index"]))
    values = [np.stack(x) for x in (geometry, root, targets, responses)]
    if not all(np.isfinite(x).all() for x in values):
        raise ValueError(f"Nonfinite data in {split}")
    return dict(zip(("geometry", "root", "targets", "response"),
                    [torch.from_numpy(x).to(device) for x in values])) | {"ids": ids, "files": files, "poses": poses}


def nmse(pred, truth):
    return (pred-truth).abs().square().sum(-1) / truth.abs().square().sum(-1).clamp_min(1e-12)


def focus_efficiency(pred, truth):
    # Normalize the predicted phasor rather than differentiating atan2;
    # clamp only protects the undefined phase of an exactly zero prediction.
    phasor = pred.conj() / pred.abs().clamp_min(1e-8)
    return (truth*phasor).sum(-1).abs().square() / truth.abs().sum(-1).square().clamp_min(1e-12)


@torch.no_grad()
def metrics(model, data, target_count=16, baseline=False, save_rows=None):
    model.eval()
    index = torch.linspace(0, data["targets"].shape[1]-1, target_count,
                           device=data["targets"].device).long()
    rows = []
    for start in range(0, len(data["geometry"]), 4):
        x = data["targets"][start:start+4][:, index]
        y = data["response"][start:start+4][:, index]
        p = (model.base(x) if baseline else
             model(x, data["geometry"][start:start+4], data["root"][start:start+4])["response"])
        mag = y.abs()
        eta = (y * torch.exp(-1j*torch.angle(p))).sum(-1).abs().square() / mag.sum(-1).square()
        amp = ((p.abs()-mag).square().sum(-1)/mag.square().sum(-1)).sqrt()
        phase = (torch.angle(p*y.conj()).abs()*mag).sum(-1)/mag.sum(-1) * (180/torch.pi)
        rows.append(torch.stack([nmse(p, y), eta, amp, phase], -1).cpu().numpy())
    matrix = np.concatenate(rows)
    rows = matrix.reshape(-1, 4)
    result = {"nmse": float(rows[:, 0].mean()), "eta_mean": float(rows[:, 1].mean()),
              "eta_p05": float(np.quantile(rows[:, 1], .05)), "eta_min": float(rows[:, 1].min()),
              "amplitude_nrmse": float(rows[:, 2].mean()), "phase_mae_deg": float(rows[:, 3].mean()),
              "geometries": len(matrix), "targets": len(rows)}
    if save_rows is not None:
        np.savez_compressed(save_rows, geometry_ids=data["ids"], metrics=matrix,
                            target_indices=index.cpu().numpy())
    return result


def plot_history(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    baseline = json.loads((out / "baseline_validation.json").read_text())
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [r["train_nmse"] for r in history], label="Random training batches")
    axes[0].plot(epochs, [r["validation"]["nmse"] for r in history], label="Held-out hand validation")
    axes[0].axhline(baseline["nmse"], ls="--", c="gray", label="Frozen H0 only")
    axes[0].set(xlabel="Epoch (sampled updates)", ylabel="Mean per-target complex NMSE")
    axes[1].plot(epochs, [100*r["validation"]["eta_mean"] for r in history], label="Mean")
    axes[1].plot(epochs, [100*r["validation"]["eta_p05"] for r in history], label="5th percentile")
    axes[1].axhline(100*baseline["eta_mean"], ls="--", c="gray", label="Frozen H0 mean")
    axes[1].set(xlabel="Epoch", ylabel="Phase-only focus efficiency (%)")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=180)
    plt.close(fig)


def save_acceptance(out, results):
    test = results["test_id"]
    acceptance = {
        "focus_95_percent_reached": test["staged"]["eta_mean"] >= .95,
        "improves_test_focus": test["staged"]["eta_mean"] > test["h0_only"]["eta_mean"],
        "improves_test_nmse": test["staged"]["nmse"] < test["h0_only"]["nmse"],
        "eta_change_percentage_points": 100*(test["staged"]["eta_mean"]-test["h0_only"]["eta_mean"]),
    }
    acceptance["recommended_for_phase_control"] = (
        acceptance["focus_95_percent_reached"] and acceptance["improves_test_focus"])
    save_json(out / "acceptance.json", acceptance)


def final_evaluate(args, device):
    out, dataset = Path(args.output_dir), Path(args.dataset)
    model = load_staged_hand_checkpoint(out / "best.pt", device)
    results = {}
    for split in ("validation", "test_id"):
        data = load_split(dataset, split, device)
        n = data["targets"].shape[1]
        results[split] = {
            "staged": metrics(model, data, n, save_rows=out / f"{split}_metrics.npz"),
            "h0_only": metrics(model, data, n, baseline=True,
                               save_rows=out / f"{split}_baseline_metrics.npz")}
        print(split, json.dumps(results[split]), flush=True)
        if split == "test_id":
            audit = json.loads((out / "dataset_audit.json").read_text(encoding="utf-8"))
            shared_pose_ids = audit["overlaps"]["train:test_id"]["poses"]
            keep = [i for i, pose in enumerate(data["poses"]) if pose not in shared_pose_ids]
            if not keep:
                raise ValueError("No test cases with unseen pose identities")
            strict = {key: value[keep] if torch.is_tensor(value) else [value[i] for i in keep]
                      for key, value in data.items()}
            results["test_novel_pose"] = {
                "excluded_shared_pose_ids": shared_pose_ids,
                "staged": metrics(model, strict, n, save_rows=out / "test_novel_pose_metrics.npz"),
                "h0_only": metrics(model, strict, n, baseline=True,
                                   save_rows=out / "test_novel_pose_baseline_metrics.npz")}
            print("test_novel_pose", json.dumps(results["test_novel_pose"]), flush=True)
            del strict
        del data
    save_json(out / "evaluation.json", results)
    save_acceptance(out, results)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset", default="outputs/hand_phase_surrogate_bem_trajectory_v1")
    parser.add_argument("--base-checkpoint", default="outputs/no_hand_train_v1/best.pt")
    parser.add_argument("--output-dir", default="outputs/staged_hand_train_v1")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--steps-per-epoch", type=int, default=64)
    parser.add_argument("--geometry-batch", type=int, default=8)
    parser.add_argument("--targets-per-geometry", type=int, default=4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--focus-weight", type=float, default=0.0)
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--audit-file", help="Reuse a completed same-session audit after checking the file inventory")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out, dataset = Path(args.output_dir), Path(args.dataset)
    if args.evaluate:
        final_evaluate(args, device)
        return
    out.mkdir(parents=True, exist_ok=True)
    if (out / "best.pt").exists():
        raise ValueError("Use a new output directory to preserve completed experiments")
    base = load_no_hand_checkpoint(args.base_checkpoint, "cpu")
    manifest = check_physics(dataset, base)
    print("Auditing split identities and physics...", flush=True)
    if args.audit_file:
        audit = json.loads(Path(args.audit_file).read_text(encoding="utf-8"))
        for split in ("train", "validation", "test_id"):
            inventory = sorted(str(p.relative_to(dataset)) for p in (dataset / "samples" / split).glob("*.npz"))
            if inventory != sorted(audit[split]["files"]):
                raise ValueError("Data inventory changed; run the full physics audit again")
    else:
        audit = audit_splits(dataset, base)
    save_json(out / "dataset_audit.json", audit)
    print("Split audit passed; loading training and validation tensors.", flush=True)
    train, val = load_split(dataset, "train", device), load_split(dataset, "validation", device)
    mean, std = train["geometry"].mean(0), train["geometry"].std(0).clamp_min(.05)
    if args.init_checkpoint:
        model = load_staged_hand_checkpoint(args.init_checkpoint, device)
        if not all(torch.equal(value.cpu(), base.state_dict()[key])
                   for key, value in model.base.state_dict().items()):
            raise ValueError("Initialization checkpoint uses a different H0")
    else:
        model = StagedHandSurrogate(base, mean, std, StagedHandConfig(width=args.width)).to(device)
    base_before = {k: v.clone() for k, v in model.base.state_dict().items()}
    cfg = vars(args) | {"hand_config": asdict(model.config), "device": device,
                        "base_sha256": sha256(Path(args.base_checkpoint)),
                        "dataset_manifest": manifest,
                        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                        "base_frozen": True, "loss": f"NMSE + {args.focus_weight} * (1 - eta)",
                        "selection": ("maximum validation eta with NMSE below H0 baseline" if args.focus_weight
                                      else "minimum validation NMSE on fixed 16 targets per geometry"),
                        "early_stop": "no >=0.2% relative selection-score improvement for 12 evaluations (after epoch 40)"}
    save_json(out / "run_config.json", cfg)
    baseline = metrics(model, val, baseline=True)
    save_json(out / "baseline_validation.json", baseline)
    print("BASELINE", json.dumps(baseline), flush=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=4,
                                                          threshold=.002, min_lr=3e-6)
    # Preserve the zero-correction model as epoch zero; never replace H0 with a
    # worse validation-NMSE model just because the training loop has started.
    def score(m):
        return 1-m["eta_mean"] if args.focus_weight else m["nmse"]
    best, significant, stale = score(baseline), score(baseline), 0
    best_epoch, stop = 0, "epoch_budget"
    def checkpoint(epoch, result):
        torch.save(dict(model=model.state_dict(), epoch=epoch, validation=result, **model.metadata()),
                   out / "best.tmp.pt")
        (out / "best.tmp.pt").replace(out / "best.pt")
    initial = metrics(model, val)
    save_json(out / "initial_validation.json", initial)
    if not args.init_checkpoint:
        checkpoint(0, initial)
    elif score(initial) < best and initial["nmse"] <= baseline["nmse"]:
        best = significant = score(initial)
        checkpoint(0, initial)
    else:
        # The fallback checkpoint must actually be the H0-only model.
        fallback = StagedHandSurrogate(base, mean, std, model.config).to(device)
        torch.save(dict(model=fallback.state_dict(), epoch=0, validation=baseline, **fallback.metadata()),
                   out / "best.pt")
        del fallback
    started = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        model.base.eval()
        losses = []
        for _ in range(args.steps_per_epoch):
            g = torch.randint(len(train["geometry"]), (args.geometry_batch,), device=device)
            t = torch.randint(train["targets"].shape[1],
                              (args.geometry_batch, args.targets_per_geometry), device=device)
            x, y = train["targets"][g[:, None], t], train["response"][g[:, None], t]
            p = model(x, train["geometry"][g], train["root"][g])["response"]
            complex_loss = nmse(p, y).mean()
            loss = complex_loss + args.focus_weight * (1-focus_efficiency(p, y).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append(complex_loss.detach())
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            validation = metrics(model, val)
            scheduler.step(score(validation))
            row = {"epoch": epoch, "seconds": time.perf_counter()-started,
                   "train_nmse": float(torch.stack(losses).mean()), "validation": validation,
                   "lr": optimizer.param_groups[0]["lr"]}
            with (out / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row)+"\n")
            print(json.dumps(row), flush=True)
            eligible = validation["nmse"] <= baseline["nmse"]
            if eligible and score(validation) < best:
                best, best_epoch = score(validation), epoch
                checkpoint(epoch, validation)
            if eligible and score(validation) < significant * .998:
                significant, stale = score(validation), 0
            else:
                stale += 1
            if epoch >= 40 and stale >= 12:
                stop = "validation_plateau"
                break
    base_unchanged = all(torch.equal(v, base_before[k]) for k, v in model.base.state_dict().items())
    if not base_unchanged:
        raise RuntimeError("Frozen no-hand base changed")
    best_model = load_staged_hand_checkpoint(out / "best.pt", device)
    chosen = metrics(best_model, val)
    save_json(out / "training_summary.json",
              {"best_epoch": best_epoch, "final_epoch": epoch, "seconds": time.perf_counter()-started,
               "stop_reason": stop, "base_bitwise_unchanged": base_unchanged,
               "validation": chosen, "h0_baseline": baseline,
               "improves_nmse": chosen["nmse"] < baseline["nmse"],
               "improves_focus": chosen["eta_mean"] > baseline["eta_mean"],
               "focus_95_percent_reached": chosen["eta_mean"] >= .95})
    plot_history(out)
    print("TRAINING_COMPLETE", json.dumps(chosen), flush=True)


if __name__ == "__main__":
    main()
