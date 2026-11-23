# Surface–Ray v3 训练与收敛监控

## 本次协议

使用已有有手数据的 2,167 个训练场景和 257 个验证场景。冻结已验收的 H₀，
训练 v3 的局部表面与声路分支。测试集不参与本轮训练或收敛判断。
此前测试集已被查看，本轮的验证改善不能当作新的独立测试结论。

参数：P=512 表面采样点、48 个声路区间中点、双层局部图编码。
每步 2 个手部场景、每场景 8 个目标、每目标全部 256 阵元；
每个调度 epoch 64 步，epoch 不等于完整遍历数据。
损失沿用 `complex NMSE + (1−phase-only eta)`，AdamW 初始 lr=3e-4，
weight decay=1e-4、梯度范数裁剪 5。P=512 是原型分辨率，不宣称积分已收敛。

## 几何缓存

同一 articulation 内，网格通过逐顶点刚体配准复用参考 SDF。
要求最大配准误差不超过 10 µm，超过则停止，不能把非刚性变化混入缓存。
每个参考网格保留表面点、单位朝外法线、面积权重和 SDF 体积。
场景查询先按实际配准出的旋转/平移变回参考坐标，包含生成器施加的额外 z 平移。

SDF 范围由该 articulation 全部场景的阵元和目标端点包围盒加 10 mm 边距确定，
直线段及其中点因此位于体积内部。
初始体积 64³，若固定抽样位置对原网格距离的第95百分位绝对误差超过 0.75 mm，
或最大误差超过 3 mm，则提升至 96³、128³；最高分辨率仍失败则停止。
抽样位置包含空间均匀点及表面附近点。此门槛只控制抽样误差，不是连续域严格误差上界。

实际缓存采用混合 SDF 查询（version 2）：通常使用三线性插值；
若 `interp(abs(SDF)) - abs(interp(SDF)) > 1e-5 m`，则回到参考三角网格
直接计算该查询点的有符号距离。纯插值在26个姿态的符号混合网格单元中未通过
原定精度门槛，因此加入精确查询，保留原门槛与 BEM 标签不变。
此操作是训练时几何预处理，不是可微姿态求导实现。
缓存保存在工作区外的 `%LOCALAPPDATA%/ultrasound_solver/surface_hand_v3_cache`。

缓存按来源文件路径、大小、mtime、参数和 seed 核对，发生变化时拒绝旧缓存。
测试场景不生成特征。数据与 SDF 可驻留 GPU；避免存储约16.81 GB逐声路 float32 缓存。
实际显存峰值以本轮记录为准。

## 监控与停止

- 从每个验证 articulation 固定取最多4个刚体变体，各取16个等间隔轨迹目标。
  覆盖全部验证 articulation，不随 epoch 随机更换。
- 每5 epoch 验证，首个 epoch 及每段训练结束也验证。
- 记录 NMSE、聚焦效率均值/第5百分位/最小值、幅值 NRMSE、加权相位 MAE。
- 最佳模型按验证平均 eta 选择，同时要求 NMSE 不差于 H₀ 基线。
- `(1−eta)` 连续8次验证没有至少0.2%的相对改善，且达到40 epoch，
  判为监控平台期；学习率由平台调度器自动降低。
- 95% 平均 eta 是质量观察线；平台期与质量达标分开报告。
- loss 或梯度出现 NaN/Inf 立即停止。每步裁剪前梯度峰值、GPU 张量峰值显存均记录。
- 每 epoch 保存可续训快照；H₀ 参数结束时逐位比较，禁止无意改写。

分段执行用于观察进展；达到 epoch 预算只表示该段结束，不自动称为收敛。
续训恢复模型、优化器、学习率调度器、CPU/CUDA RNG 和平台期计数。
选定最终候选后，在全部257验证场景×128目标上复核，并做诊断性分支关闭比较。
关闭分支不是独立训练的结构消融，不能据此宣称严格因果贡献。

## 操作

```powershell
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/surface_training_cache.py
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/train_surface_hand_surrogate.py --epochs 20
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/train_surface_hand_surrogate.py --epochs 80 --resume
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/train_surface_hand_surrogate.py --full-evaluate
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/diagnose_surface_hand_training.py
```

续训 epochs 是总 epoch 上限，不是新增 epoch 数；不能修改训练批次、seed、学习率初值、
无手 checkpoint 或缓存配置。若要另做实验，使用新的输出目录。

## 产物入口

- `%LOCALAPPDATA%/ultrasound_solver/surface_hand_v3_cache/summary.json`：缓存数量、刚体配准与 SDF 查询误差。
- `outputs/surface_hand_v3_train/cache_quality.json`：归档的缓存质量记录。
- `outputs/surface_hand_v3_train/run_config.json`：数据、抽样、参数与冻结基座哈希。
- `outputs/surface_hand_v3_train/progress.json`：最近完成 epoch 的进展。
- `outputs/surface_hand_v3_train/history.jsonl`：完整监控曲线数据。
- `outputs/surface_hand_v3_train/training_curves.png`：训练/验证误差与聚焦效率曲线。
- `outputs/surface_hand_v3_train/best.pt`：验证选出的最佳推理模型。
- `outputs/surface_hand_v3_train/latest.pt`：含优化器和随机状态的续训快照。
- `outputs/surface_hand_v3_train/training_summary.json`：停止原因与质量判定。
- `outputs/surface_hand_v3_train/evaluation.json`：最终完整验证与分支诊断。
- `outputs/surface_hand_v3_train/diagnostics.json`：articulation 分组配对统计、512/1024/2048点固定权重采样敏感性。
- `outputs/surface_hand_v3_train/validation_diagnostics.png`：分组收益和完整验证集效率分布。
- `outputs/surface_hand_v3_train/RESULTS.md`：基于实际数值自动生成的中文报告。

正式实验已在第155轮按验证平台规则停止，最佳模型为第115轮。
完整验证平均聚焦效率69.0066%，H₀基线65.0813%；95%观察线未达到。
结果与限制见 [SURFACE_HAND_V3_RESULTS.md](SURFACE_HAND_V3_RESULTS.md)。
