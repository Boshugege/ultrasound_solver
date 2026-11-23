# 无手预训练后加入手部：分阶段响应模型

## 本轮目标

在已经通过独立测试的无手复响应模型上接入手部条件分支，并进行实际训练。
固定 `H0`，仅学习手部造成的复数变化：

`H_hat(x,e,h) = H0_hat(x,e) + ΔH_hat(x,e,h)`。

H 是完整复响应，硬件指令仍为 `phase=-arg(H)`、单位振幅。未采用可变振幅控制。
无手通过显式 `has_hand=False` 表示，不使用零 MANO 参数代替。

## 架构与边界

```mermaid
flowchart LR
    X[目标位置 x 与阵元位置 e] --> B[冻结无手模型 H0 / 坐标 latent Q]
    H[MANO shape 10 + pose 45 + rotation 3] --> G[手部编码器]
    R[手腕世界位置] --> C[绝对与相对三维位置 + Fourier 特征]
    X --> C
    B --> L[投影后的无手 latent]
    L --> D[共享散射解码器]
    G --> D
    C --> D
    D --> E[复残差包络]
    X --> P["exp(ikr)/r × 固定阵元增益"]
    E --> M[复数乘法]
    P --> M
    M --> ADD[复数相加]
    B --> ADD
    ADD --> OUT["H_hat → phase = -arg(H_hat)"]
```

无手模型使用圆孔径对称性简化了输入；该简化不能用于表达手的位置和朝向。
散射分支新增目标绝对位置、目标相对手腕位置、阵元相对手腕位置，均保留完整 xyz；
另输入 58 维形状/关节/整体旋转参数，手腕平移通过相对坐标表达。
几何标准化的均值和标准差仅从训练集计算。

学习复残差采用 `ΔH=exp(ikr)/r × gain × complex_envelope`；
它不是 `ΔH=H0×mask`，因此在孔径方向性零点附近仍能产生非零散射。
这里的 carrier 只是数值参数化先验，不是假设所有散射都走直线传播。
固定增益仅在各个物理响应分量中乘一次。

模型复用无手编码器 latent，另训练投影层、手部编码器和残差解码器。
初始残差输出层为零，因此第一次训练更新前严格回到 `H0`。
默认残差网络宽 128、3 层 SiLU、dropout 0.05；手部编码宽 64。
这轮是低维 MANO 条件基线，尚未显式使用表面点、法线或声路遮挡特征。

## 数据与物理一致性

复用 `outputs/hand_phase_surrogate_bem_trajectory_v1`：

| 分组 | 已有手部场景数 | 每场景目标数 |
|---|---:|---:|
| train | 2,167 | 128 |
| validation | 257 | 128 |
| test_id | 248 | 128 |

训练前逐场景检查频率、声速、孔径、底部反射条件，并核对阵列位置和固定增益。
只读取测试样本身份元数据用于排除分组泄漏；训练和选模阶段不加载测试目标或响应。
按 shape source 和 articulation 检查分组互斥，记录 pose source 是否重复。
所有刚体变体与轨迹目标保留在其原始分组内。

数据集计划 4,096 个场景，当前完成 2,672 个，不能将计划规模写成实际训练规模。
原先训练的 emitter_v2 曾只读取较早的部分数据，因此不能直接把旧历史指标与本轮指标当作
严格架构 A/B。本轮可靠对照是在完全相同的数据上比较 `H0 only` 与 `H0 + hand residual`。

## 优化与判断

先仅训练手部残差，无手基础模型参数冻结。逐目标 complex NMSE 均值作为唯一损失；
相同归一化下，残差复误差和总响应复误差完全相等，不重复计权。
训练中每步随机取 8 个场景、每场景 4 个目标；每个调度 epoch 64 次更新。
因此 epoch 不是完整数据遍历。所有 256 阵元参与每个选中目标的 loss。

验证固定使用每个验证场景的 16 个等间隔轨迹目标，避免每次随机采样导致比较波动；
以其 NMSE 选择 checkpoint，平台期降低学习率。
若连续 12 次验证没有至少 0.2% 的相对改善，且已达到 40 epoch，则停止。
停止只代表优化平台期，不能自动宣称模型质量合格。

训练起点也保存成候选 checkpoint；若训练后的验证误差均比 `H0` 更差，则保留 epoch 0。
另报告聚焦效率均值、第5百分位、最小值、幅值 NRMSE 与幅值加权相位 MAE。
最终选模后才执行完整验证集及独立 test_id 的 128 目标评估。
审计发现 test_id 与训练集共享一个 pose source（14355），但 shape/articulation 仍互斥；
故完整 test_id 保留报告，另增加同时排除该来源的 232 场景、29,696 目标严格未见姿态子集。
95% 平均聚焦效率作为本轮质量观察线；若未达到会明确报告，不将平台期等同于目标达成。

首轮训练表明 NMSE 下降但聚焦变差，因此进行第二轮验证集驱动的迭代：
从第一轮最佳 checkpoint 继续训练，增加 `1-eta` 损失，权重为 1。
第二轮按最高验证聚焦效率选模，同时要求 NMSE 不高于 H0 基线；平台期规则改用 `1-eta`。
若不满足选模条件则保留零残差 H0 候选。两轮均冻结 H0，未根据测试结果调整模型。
最终实验未达到聚焦质量目标，详见结果报告。

## 可复现命令

```powershell
& C:\Users\Admin\miniconda3\envs\srt\python.exe -m pytest tests/test_staged_hand_surrogate.py tests/test_no_hand_surrogate.py -q
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/train_staged_hand_surrogate.py
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/train_staged_hand_surrogate.py `
  --output-dir outputs/staged_hand_train_focus_v2 `
  --init-checkpoint outputs/staged_hand_train_v1/best.pt --focus-weight 1.0
& C:\Users\Admin\miniconda3\envs\srt\python.exe -u scripts/hand_dataset/train_staged_hand_surrogate.py `
  --output-dir outputs/staged_hand_train_focus_v2 --evaluate
```

加载入口：

```python
from algorithm.training.staged_hand_surrogate import load_staged_hand_checkpoint
model = load_staged_hand_checkpoint("outputs/staged_hand_train_v1/best.pt", "cuda")
# targets: (B,T,3); geometry: (B,58); root_translation: (B,3)
prediction = model(targets, geometry, root_translation, has_hand=True)
H, phase = prediction["response"], prediction["phase"]
# 无手时无需 MANO 输入
H0 = model(targets, has_hand=False)["response"]
```

checkpoint 自包含无手参数和统计量，推理不依赖原始 base checkpoint 路径，
也不需要运行 BEM、CuPy 或 MANO mesh 生成。

## 检查与下一阶段

- [x] 实现复用 H0 的手部散射分支
- [x] 显式有手/无手分支与零初始化
- [x] 7 项测试通过：固定基础、目标梯度、checkpoint、增益、孔径零点、聚焦损失等契约
- [x] 实现分组审计、训练和独立测试入口
- [x] 完成两轮实际训练和完整独立测试
- [ ] 聚焦质量目标（95%）——本次未通过，不能称为高质量有手模型

结果见 [STAGED_HAND_RESPONSE_RESULTS.md](STAGED_HAND_RESPONSE_RESULTS.md)。

若泛化不足，优先补充表面/局部遮挡几何或增加独立手型与关节姿态覆盖，
不能仅靠同一手姿增加轨迹目标掩盖问题。
是否联合微调 H0 应依据验证收益决定；当前阶段保持 H0 冻结以确保无手性能保留。
