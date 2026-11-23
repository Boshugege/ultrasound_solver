"""Paired validation statistics and fixed-weight surface sampling sensitivity."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_surface_hand_surrogate import evaluate, monitor_indices
from surface_training_cache import CACHE_DEFAULT, SurfaceTrainingBank
from algorithm.training.surface_hand_geometry import sample_surface
from algorithm.training.surface_hand_surrogate import load_surface_hand_checkpoint
from train_staged_hand_surrogate import save_json


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset", default="outputs/hand_phase_surrogate_bem_trajectory_v1")
    parser.add_argument("--cache", default=str(CACHE_DEFAULT))
    parser.add_argument("--output-dir", default="outputs/surface_hand_v3_train")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out, dataset = Path(args.output_dir), Path(args.dataset)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank = SurfaceTrainingBank(dataset, args.cache, "validation", device)
    model = load_surface_hand_checkpoint(out / "best.pt", device)
    with np.load(out / "full_validation_metrics.npz") as a, np.load(out / "full_validation_baseline.npz") as b:
        if not np.array_equal(a["geometry_ids"], b["geometry_ids"]):
            raise ValueError("Unpaired geometry order")
        if not np.array_equal(a["target_indices"], b["target_indices"]):
            raise ValueError("Unpaired targets")
        ids = a["geometry_ids"].copy()
        trained, baseline = a["metrics"].copy(), b["metrics"].copy()
    groups = dict(zip(bank.ids, bank.articulations))
    articulation = np.asarray([groups[int(i)] for i in ids])
    records = []
    for key in np.unique(articulation):
        mask = articulation == key
        records.append({"articulation": int(key), "geometries": int(mask.sum()),
                        "h0_eta": float(baseline[mask, :, 1].mean()),
                        "v3_eta": float(trained[mask, :, 1].mean()),
                        "delta_eta": float((trained[mask, :, 1]-baseline[mask, :, 1]).mean())})
    # Resample articulation clusters, preserving each selected cluster's full target count.
    rng = np.random.default_rng(20261123)
    weights = np.array([r["geometries"] for r in records])
    differences = np.array([r["delta_eta"] for r in records])
    samples = rng.integers(len(records), size=(10000, len(records)))
    boot = (differences[samples]*weights[samples]).sum(1)/weights[samples].sum(1)
    report = {
        "scope": "Development validation only; intervals do not correct for model selection",
        "by_articulation": records,
        "paired_cluster_bootstrap_delta_eta_ci95": np.quantile(boot, [.025, .975]).tolist(),
        "improved_articulations": int((differences > 0).sum()),
        "articulation_count": len(records),
        "improved_target_fraction": float((trained[..., 1] > baseline[..., 1]).mean()),
        "targets_at_least_95_percent": float((trained[..., 1] >= .95).mean()),
        "sensitivity_scope": "Frozen weights, same monitor; changed sampling is not retraining or quadrature convergence",
    }
    shape_by_id = {}
    for path in sorted((dataset / "samples" / "validation").glob("*.npz")):
        with np.load(path) as sample:
            shape_by_id[int(sample["geometry_id"])] = int(sample["shape_source_index"])
    shapes = np.asarray([shape_by_id[int(i)] for i in ids])
    shape_records = []
    for key in np.unique(shapes):
        mask = shapes == key
        shape_records.append({"shape_source": int(key), "geometries": int(mask.sum()),
                              "delta_eta": float((trained[mask, :, 1]-baseline[mask, :, 1]).mean())})
    shape_weights = np.array([r["geometries"] for r in shape_records])
    shape_differences = np.array([r["delta_eta"] for r in shape_records])
    shape_samples = rng.integers(len(shape_records), size=(10000, len(shape_records)))
    shape_boot = ((shape_weights[shape_samples]*shape_differences[shape_samples]).sum(1)
                  / shape_weights[shape_samples].sum(1))
    report["by_shape_source"] = shape_records
    report["paired_shape_bootstrap_delta_eta_ci95"] = np.quantile(shape_boot, [.025, .975]).tolist()
    monitor = monitor_indices(bank)
    sensitivity = {"original_512": evaluate(model, bank, monitor)}
    for count in (512, 1024, 2048):
        fields = {k: [] for k in ("points", "normals", "areas")}
        sampled = {}
        for g, key in enumerate(bank.articulations):
            if key not in sampled:
                mesh = bank.meshes[key]
                sampled[key] = [torch.as_tensor(v, device=device) for v in sample_surface(
                    mesh.points, mesh.faces.reshape(-1, 4)[:, 1:], count, 20261124+key)]
            points, normals, areas = sampled[key]
            rotation, translation = bank.data["rotations"][g], bank.data["translations"][g]
            fields["points"].append(points @ rotation+translation)
            fields["normals"].append(normals @ rotation)
            fields["areas"].append(areas)
        for name, values in fields.items():
            bank.data[name] = torch.stack(values)
        sensitivity[f"resampled_{count}"] = evaluate(model, bank, monitor)
        print("SURFACE_SENSITIVITY", count, json.dumps(sensitivity[f"resampled_{count}"]), flush=True)
    report["surface_sampling_sensitivity"] = sensitivity
    report["sdf_exact_corrections"] = bank.mesh_corrections
    report["sdf_queries"] = bank.sdf_queries
    save_json(out / "diagnostics.json", report)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(np.arange(len(records)), 100*differences)
    axes[0].axhline(0, color="gray", lw=1)
    axes[0].set(xticks=np.arange(len(records)), xticklabels=[r["articulation"] for r in records],
                xlabel="Held-out articulation", ylabel="V3 minus H0 focus efficiency (pp)")
    axes[0].tick_params(axis="x", rotation=60)
    for data, label in ((baseline, "H0"), (trained, "Surface-Ray v3")):
        x = np.sort(data[..., 1].ravel())
        axes[1].plot(100*x, np.linspace(0, 1, len(x)), label=label)
    axes[1].set(xlabel="Phase-only focus efficiency (%)", ylabel="Fraction of validation targets")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "validation_diagnostics.png", dpi=180)
    plt.close(fig)
    training = json.loads((out / "training_summary.json").read_text())
    evaluation = json.loads((out / "evaluation.json").read_text())
    cache = json.loads((Path(args.cache) / "summary.json").read_text())
    save_json(out / "cache_quality.json", cache)
    audit = json.loads((out / "dataset_audit.json").read_text())
    history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    h0, v3 = evaluation["h0_baseline"], evaluation["full_validation"]
    ci = report["paired_cluster_bootstrap_delta_eta_ci95"]
    lines = [
        "# Surface–Ray v3 训练结果", "",
        f"训练停止原因：`{training['stop_reason']}`；完成 {training['final_epoch']} 个调度 epoch，"
        f"最佳模型来自 epoch {training['best_epoch']}。", "",
        f"完整开发验证集平均 phase-only 聚焦效率由 {100*h0['eta_mean']:.2f}% 提升至 "
        f"{100*v3['eta_mean']:.2f}%，变化 {100*(v3['eta_mean']-h0['eta_mean']):+.2f} 个百分点。"
        f"95% 平均效率观察线：{'达到' if v3['eta_mean'] >= .95 else '未达到'}。", "",
        "## 完整验证", "",
        f"{v3['geometries']} 场景 × {trained.shape[1]} 目标，共{v3['targets']:,}目标；"
        f"每目标{len(model.base.centers_m)}阵元。", "",
        "| 指标 | 冻结 H₀ | Surface–Ray v3 |", "|---|---:|---:|",
    ]
    for key, label, scale in (("eta_mean", "聚焦效率均值 (%)", 100),
                               ("eta_p05", "聚焦效率第5百分位 (%)", 100),
                               ("eta_min", "最差聚焦效率 (%)", 100),
                               ("nmse", "复响应 NMSE", 1),
                               ("amplitude_nrmse", "幅值 NRMSE", 1),
                               ("phase_mae_deg", "幅值加权相位 MAE (°)", 1)):
        lines.append(f"| {label} | {h0[key]*scale:.4f} | {v3[key]*scale:.4f} |")
    lines += [
        "", "效率定义：`eta = |Σ H_true,i exp(−j arg(H_pred,i))|² / (Σ |H_true,i|)²`，"
        "表示固定单位振幅条件下，相对于真实响应最优相位控制的焦点强度比。"
        "不是相位误差百分比，也不是声压振幅比。", "",
        f"{len(records)} 个验证 articulation 中 {report['improved_articulations']} 个的平均效率改善；"
        f"{100*report['improved_target_fraction']:.2f}% 的目标改善，"
        f"{100*report['targets_at_least_95_percent']:.2f}% 的目标效率达到95%。", "",
        f"以 articulation 为簇做10,000次配对 bootstrap，平均效率变化的描述性95%区间为"
        f"[{100*ci[0]:.2f}, {100*ci[1]:.2f}] 个百分点。此区间没有校正模型选择，"
        "只反映已有开发验证集内部的分组波动，不是独立泛化证明。"
        f"考虑同手型下 articulation 的相关性，另按{len(shape_records)}个手型来源聚类，"
        f"区间为[{100*report['paired_shape_bootstrap_delta_eta_ci95'][0]:.2f}, "
        f"{100*report['paired_shape_bootstrap_delta_eta_ci95'][1]:.2f}]个百分点；"
        "手型数量很少，区间仅作探索性描述。", "",
        "## 收敛过程", "",
        "| Epoch | 训练 NMSE | 训练 eta (%) | 验证 NMSE | 验证 eta (%) | 学习率 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in history:
        lines.append(f"| {row['epoch']} | {row['train_nmse']:.4f} | {100*row['train_eta']:.2f} | "
                     f"{row['validation']['nmse']:.4f} | {100*row['validation']['eta_mean']:.2f} | {row['lr']:.3g} |")
    lines += [
        "", "每 epoch 64次随机更新，每次2场景×8目标；epoch不是完整数据遍历。"
        f"固定监控{len(monitor)}场景×16目标，覆盖全部{len(records)}个验证 articulation。训练行仅统计该 epoch "
        "的随机批次，不能与固定验证集直接视作同分布误差。", "",
        "选择规则为最大验证 eta，且 NMSE 不差于 H₀。至少40 epoch 后，连续8次验证"
        "没有让 `(1−eta)` 相对下降0.2%即停止为平台；达到分段 epoch 上限不算收敛。", "",
        f"累计训练循环耗时 {training['seconds']/60:.2f} 分钟（不含初始缓存和数据加载）；"
        f"各分段观测到的峰值 GPU 张量分配 {max(r['peak_allocated_mb'] or 0 for r in history):.1f} MiB"
        "（不是进程总显存）。", "",
        f"H₀ 结束时逐位未变：{training['base_bitwise_unchanged']}；"
        f"已记录裁剪前梯度范数峰值 {max(r['gradient_norm_max_before_clip'] for r in history):.3f}"
        "（仅含记录了验证的 epoch）；梯度裁剪阈值5，训练器逐步检查非有限值。", "",
        "## 分支与采样诊断", "",
        "以下使用同一最佳 checkpoint，不重新训练；关闭分支不等价于独立结构消融。", "",
        "| 监控集推理方式 | 平均 eta (%) | NMSE |", "|---|---:|---:|",
    ]
    for name, metrics in evaluation["branch_diagnostics_monitor"].items():
        lines.append(f"| {name} | {100*metrics['eta_mean']:.2f} | {metrics['nmse']:.4f} |")
    lines += ["", "| 表面采样 | 平均 eta (%) | NMSE |", "|---|---:|---:|"]
    for name, metrics in sensitivity.items():
        lines.append(f"| {name} | {100*metrics['eta_mean']:.2f} | {metrics['nmse']:.4f} |")
    lines += [
        "", "重采样使用不同固定种子；1024/2048点同时改变局部图的邻域尺度，"
        "因此这里只检查固定权重的采样敏感性，不宣称积分收敛。"
        "声路S=48尚未做S=96重新训练或精确网格交线验收。", "",
        "## 数据与缓存质量", "",
        f"{cache['articulations']}个参考 articulation / {cache['geometries']} 个训练与验证场景复用刚体缓存。"
        f"抽样 SDF 误差：各姿态p95的最大值 "
        f"{1000*max(r['sdf_error_p95_m'] for r in cache['records']):.4f} mm，"
        f"所有抽样最大值 {1000*max(r['sdf_error_max_m'] for r in cache['records']):.4f} mm。", "",
        "SDF采用三线性插值，并对符号混合网格单元回到原三角网格直接计算；"
        "误差门槛维持p95≤0.75 mm、最大≤3 mm。此检查不是连续空间的误差保证。"
        "几何缓存位于工作区外，汇总归档在 `cache_quality.json`。", "",
        f"训练{audit['train']['geometries']}场景/{audit['train']['articulations']} articulation，"
        f"验证{audit['validation']['geometries']}场景/{audit['validation']['articulations']} articulation。"
        "本轮只读取test_id元数据做物理与分组检查，不读取测试响应；"
        "旧实验已看过原测试集，独立验收仍需新手型/姿态数据。", "",
        "## 产物与复现", "",
        "- `best.pt`：最佳推理模型，`latest.pt`：优化器及随机状态齐全的续训快照。",
        "- `training_curves.png`、`validation_diagnostics.png`：收敛及完整验证分布。",
        "- `evaluation.json`、`diagnostics.json`、`full_validation_metrics.npz`：可复查数值。",
        "- 训练命令与平台规则见 `docs/SURFACE_HAND_V3_TRAINING.md`。",
        "- 完整验证：`python scripts/hand_dataset/train_surface_hand_surrogate.py --full-evaluate`。",
        "- 本报告与诊断：`python scripts/hand_dataset/diagnose_surface_hand_training.py`。",
        "",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
