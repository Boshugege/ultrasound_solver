"""Train/evaluate a no-hand model; test splits are opened only with --evaluate."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from algorithm.training.no_hand_surrogate import (
    NoHandConfig, NoHandResponseSurrogate, load_no_hand_checkpoint,
)


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def load_split(path, device):
    with np.load(path) as data:
        return (torch.from_numpy(data["target_world_m"]).to(device),
                torch.from_numpy(data["response"]).to(device))


def nmse(pred, truth):
    return ((pred-truth).abs().square().sum(-1) /
            truth.abs().square().sum(-1).clamp_min(1e-12))


@torch.no_grad()
def evaluate(model, data, return_rows=False):
    targets, truth = data
    model.eval()
    rows = []
    for x, y in zip(targets.split(64), truth.split(64)):
        p = model(x)
        magnitude = y.abs()
        phase_error = torch.angle(p * y.conj()).abs()
        eta = (y * torch.exp(-1j * torch.angle(p))).sum(-1).abs().square() / magnitude.sum(-1).square()
        amp = ((p.abs()-magnitude).square().sum(-1) / magnitude.square().sum(-1)).sqrt()
        phase = (phase_error * magnitude).sum(-1) / magnitude.sum(-1)
        rows.append(torch.stack([nmse(p, y), eta, amp, phase * (180/torch.pi)], -1).cpu().numpy())
    rows = np.concatenate(rows)
    metrics = {"nmse": float(rows[:, 0].mean()),
               "nmse_p95": float(np.quantile(rows[:, 0], .95)),
               "eta_mean": float(rows[:, 1].mean()),
               "eta_p05": float(np.quantile(rows[:, 1], .05)),
               "eta_min": float(rows[:, 1].min()),
               "amplitude_nrmse": float(rows[:, 2].mean()),
               "weighted_phase_mae_deg": float(rows[:, 3].mean())}
    return (metrics, rows) if return_rows else metrics


def quality_passed(metrics):
    return (metrics["nmse"] <= 1e-3 and metrics["eta_mean"] >= .99 and
            metrics["eta_p05"] >= .98 and metrics["eta_min"] >= .95 and
            metrics["amplitude_nrmse"] <= .03)


def plot_history(out, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    epoch = [row["epoch"] for row in history]
    ax[0].semilogy(epoch, [r["train_nmse"] for r in history], label="Training")
    ax[0].semilogy(epoch, [r["nmse"] for r in history], label="Validation")
    ax[0].axhline(1e-3, color="gray", ls="--", label="Acceptance threshold")
    ax[0].set(xlabel="Epoch", ylabel="Complex NMSE")
    ax[0].legend()
    ax[1].plot(epoch, [100*r["eta_mean"] for r in history], label="Mean")
    ax[1].plot(epoch, [100*r["eta_p05"] for r in history], label="5th percentile")
    ax[1].set(xlabel="Epoch", ylabel="Phase-only focus efficiency (%)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=180)
    plt.close(fig)


def final_evaluation(args, device):
    out, dataset = Path(args.output_dir), Path(args.dataset)
    model = load_no_hand_checkpoint(out / "best.pt", device)
    results = {}
    for split in ("validation", "test", "spatial_test"):
        data = load_split(dataset / f"{split}.npz", device)
        metrics, rows = evaluate(model, data, True)
        results[split] = metrics
        results[split]["quality_passed"] = quality_passed(metrics)
        # Baseline has the same 1/r normalization as the aperture teacher.
        class PointBaseline:
            def eval(self):
                return self
            def __call__(self, targets):
                _, r = model.pair_features(targets)
                return torch.polar(1/r, model.wave_number*r) * model.amplitudes
        results[split]["point_baseline"] = evaluate(PointBaseline(), data)
        np.savez_compressed(out / f"{split}_evaluation.npz",
                            targets=data[0].cpu().numpy(), metrics=rows)
    results["checkpoint"] = str((out / "best.pt").resolve())
    save_json(out / "evaluation.json", results)
    print(json.dumps(results, indent=2), flush=True)
    plot_evaluation(out)


def plot_evaluation(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for column, split in enumerate(("test", "spatial_test")):
        data = np.load(out / f"{split}_evaluation.npz")
        xyz, rows = data["targets"] * 1000, data["metrics"]
        p = axes[0, column].scatter(xyz[:, 0], xyz[:, 2], c=rows[:, 0], s=7,
                                   norm=matplotlib.colors.LogNorm())
        fig.colorbar(p, ax=axes[0, column], label="Complex NMSE")
        axes[0, column].set(title=split, xlabel="x (mm)", ylabel="z (mm)")
        axes[1, column].hist(rows[:, 1]*100, bins=40)
        axes[1, column].set(xlabel="Focus efficiency (%)", ylabel="Targets")
        axes[1, column].ticklabel_format(axis="x", style="plain", useOffset=False)
        axes[1, column].tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(out / "test_spatial_metrics.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset", default="outputs/no_hand_dataset_v1")
    parser.add_argument("--output-dir", default="outputs/no_hand_train_v1")
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--steps-per-epoch", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.evaluate:
        final_evaluation(args, device)
        return
    out, dataset = Path(args.output_dir), Path(args.dataset)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "best.pt").exists():
        raise ValueError("Use a new output directory to preserve previous experiments")
    array = np.load(dataset / "array_metadata.npz")
    train = load_split(dataset / "train.npz", device)
    validation = load_split(dataset / "validation.npz", device)
    model = (load_no_hand_checkpoint(args.init_checkpoint, device) if args.init_checkpoint else
             NoHandResponseSurrogate(array["centers_m"], float(array["wave_number"]),
                                      array["amplitudes"], NoHandConfig(args.width, args.depth)).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=5,
                                                          threshold=.01, min_lr=1e-6)
    configuration = vars(args) | {"device": device, "torch_version": torch.__version__,
                                  "parameters": sum(p.numel() for p in model.parameters()),
                                  "sampling": "random target batches with replacement; 32 steps per epoch by default",
                                  "acceptance": {"nmse_max": .001, "eta_mean_min": .99,
                                                 "eta_p05_min": .98, "eta_min": .95,
                                                 "amplitude_nrmse_max": .03},
                                  "early_stop": "After epoch 60, quality passes and validation NMSE spread over 6 evaluations <1e-5"}
    save_json(out / "run_config.json", configuration)
    best, best_epoch, history = float("inf"), 0, []
    started = time.perf_counter()
    initial = evaluate(model, validation)
    print(f"INITIAL {json.dumps(initial)}", flush=True)
    save_json(out / "initial_metrics.json", initial)
    stop_reason = "epoch_budget"
    for epoch in range(1, args.epochs+1):
        model.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            index = torch.randint(len(train[0]), (args.batch_size,), device=device)
            prediction = model(train[0][index])
            loss = nmse(prediction, train[1][index]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
            losses.append(loss.detach())
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            metrics = evaluate(model, validation)
            scheduler.step(metrics["nmse"])
            row = dict(epoch=epoch, train_nmse=float(torch.stack(losses).mean()),
                       seconds=time.perf_counter()-started, lr=optimizer.param_groups[0]["lr"], **metrics)
            history.append(row)
            with (out / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row)+"\n")
            if metrics["nmse"] < best:
                best, best_epoch = metrics["nmse"], epoch
                checkpoint = dict(model=model.state_dict(), epoch=epoch, validation=metrics,
                                  **model.checkpoint_metadata())
                torch.save(checkpoint, out / "best.tmp.pt")
                (out / "best.tmp.pt").replace(out / "best.pt")
            print(json.dumps(row), flush=True)
            if epoch >= 60 and quality_passed(metrics) and len(history) >= 6:
                recent = [r["nmse"] for r in history[-6:]]
                if max(recent)-min(recent) < 1e-5:
                    stop_reason = "quality_and_validation_stability"
                    break
    best_model = load_no_hand_checkpoint(out / "best.pt", device)
    metrics = evaluate(best_model, validation)
    save_json(out / "training_summary.json",
              dict(best_epoch=best_epoch, final_epoch=epoch, seconds=time.perf_counter()-started,
                   stop_reason=stop_reason, validation=metrics, quality_passed=quality_passed(metrics),
                   stable_convergence=stop_reason == "quality_and_validation_stability"))
    plot_history(out, history)
    print(f"TRAINING_COMPLETE best_epoch={best_epoch} quality={quality_passed(metrics)} stop={stop_reason}", flush=True)


if __name__ == "__main__":
    main()
