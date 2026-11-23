# 无手复响应模型：设计与实验

## 目标和物理定义

先学习无手响应 `H0(x,e)`，随后用于 `H(x,e,hand)=H0(x,e)+ΔHhand(x,e,hand)`。
硬件只控制相位：`w=exp(-i arg(H))`；固定校准增益只在响应中乘一次。
本阶段不启动有手训练，也不把 MANO 零参数误当作无手。

沿用有手数据的 SonicSurface 256 阵元、40 kHz、声速 343 m/s、9.8 mm 孔径和 z=0 刚性挡板。
Teacher 是 `FocusSession` 空障碍物路径，直接积分阶数 32×128，包含孔径方向性。
使用等价融合 CUDA 积分加快标签生成，并在生成前与真实 `FocusSession.response_row`
对照，还以 64×256 阶积分检查精度。无手不需要 GMRES。

## 模型

`H0_hat = gain_e × exp(ikr)/r × D0(Q(features))`

- Q：可复用的共享坐标编码器，3 层、宽 64 的 SiLU MLP。
- D0：两个实数输出，表示可正可负的复包络实部和虚部。
- 输入：`cos(theta), cos²(theta), r/0.1, 0.1/r, z/0.1`。
- 高频传播相位采用物理解析表达；孔径方向性、近场修正由网络学习。
- 没有将 teacher 响应作为输入；输出仍是完整复响应，单位 1/m。
- 该轴对称表示适用于一致圆孔径和单一底部挡板；新增侧壁、异构孔径或频率需要扩展模型。
- 后续散射分支不能仅依赖这些轴对称特征，还需目标/阵元三维坐标与手部几何，
  以保留相对手部的位置和方位；可通过 `return_latent=True` 复用 Q。

选择解析传播项是明确的物理先验，故收敛结果不能解释为纯坐标黑盒网络已学会所有传播规律。

## 数据与验收

目标范围：x/y 20–160 mm，z 25–145 mm。
20,000 训练目标，2,000 验证目标，2,000 独立同分布测试目标；
另 2,000 空间留出测试目标位于 x/y 75–105 mm，z 70–100 mm。
训练、验证和普通测试完全排除该空间块。所有阵元随目标一起划分，不随机拆分阵元对。

优化目标为逐目标 complex NMSE 的平均值。随机目标批次（每个 epoch 默认 32 步，
每步 32 个目标），这里 epoch 是训练调度单位，不是完整遍历数据。
只使用训练集更新参数，验证集决定降学习率、最佳 checkpoint 和停止；
测试文件仅在独立 `--evaluate` 命令中读取。

预先固定验收门槛：

| 指标 | 门槛 |
|---|---:|
| 平均 complex NMSE | ≤0.001 |
| 相位聚焦效率均值 | ≥99% |
| 聚焦效率第5百分位 | ≥98% |
| 聚焦效率最小值 | ≥95% |
| 平均幅值 NRMSE | ≤3% |

聚焦效率 `eta = |Σ Hteacher exp(-i arg(Hpred))|² / (Σ |Hteacher|)²`。
绝对相位误差按 teacher 幅值加权；避免近零响应阵元的无意义相位主导统计。
至少训练 60 epoch，且连续 6 次验证 NMSE 的极差低于 1e-5、质量达标才提前结束。
达到 epoch 预算不自动称为收敛。保存随机初始化指标、曲线、best checkpoint 和各次实验配置。

## 操作命令（PowerShell）

```powershell
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/generate_no_hand_dataset.py
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/train_no_hand_surrogate.py
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/train_no_hand_surrogate.py --evaluate
```

推理入口：`algorithm.training.no_hand_surrogate.load_no_hand_checkpoint(path, device)`；
输入 `(T,3)` 或 `(B,T,3)` 米制坐标，输出 `(T,E)` 或 `(B,T,E)` 复响应。
使用 `-torch.angle(H)` 得到相位。加载后不需要 teacher、CuPy 或 MANO。

## 实施进度

- [x] 核对正式 teacher 与阵列定义
- [x] 实现无手数据生成和 teacher 数值一致性检查
- [x] 实现可复用 Q/D0、训练/独立测试与曲线导出
- [x] 实际训练、依据验证集迭代：第 110 epoch 达成质量与稳定性条件
- [x] 独立测试与空间留出验收、结果报告

实际结果见 [NO_HAND_RESPONSE_RESULTS.md](NO_HAND_RESPONSE_RESULTS.md)。
