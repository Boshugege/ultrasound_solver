# Surface–Ray v3：表面、法线与声路遮挡条件模型

## 设计结论与当前状态

保留已经验收的无手模型 H₀，重新设计手部散射分支为“局部表面传播＋声路修正”。
模型直接读取世界坐标中的闭合手部网格特征，取代仅靠 MANO 全局参数解释局部声学交互的方式。

本文下方保留结构设计阶段的验证快照。后续已经接入批量训练器与几何缓存，
训练协议见 [SURFACE_HAND_V3_TRAINING.md](SURFACE_HAND_V3_TRAINING.md)，
实际训练结果见 [SURFACE_HAND_V3_RESULTS.md](SURFACE_HAND_V3_RESULTS.md)：
第155轮进入验证平台，完整验证平均聚焦效率69.01%，95%观察目标尚未达到。
此前有手测试约67%的聚焦效率属于旧版结果，不能归属于此结构。

当前原型包含 **97,236 个可训练参数＋8,834 个冻结无手参数**。
14 项回归测试通过；真实 geometry 000000、512 表面点、4 目标×256 阵元前向与梯度连通性验证通过。
无手 checkpoint 未改写，未读取新的声学响应标签，未运行优化器。

## 1. 总体结构

目标是预测完整复响应，而非直接预测控制相位：

`H_hat(x,e,S) = H0_hat(x,e) + ΔH_ray(x,e,S) + ΔH_surface(x,e,S)`。

硬件仍使用 `w_e = exp(-i arg(H_hat_e))`，发射幅度固定。

```mermaid
flowchart TB
    M["闭合手部网格<br/>世界坐标、朝外法线"] --> Q["面积分层采样<br/>表面点 / 单位法线 / 面积权重"]
    Q --> G["局部 kNN 消息传递<br/>逐点 token + 面积加权全局 token"]
    E["阵元坐标 e"] --> U["阵元条件复表面声压预测"]
    G --> U
    Q --> U
    U --> US["U_hat(s,e)<br/>显式 exp(ik|s-e|)/|s-e|"]
    X["目标坐标 x"] --> K["半空间法向 Green 导数<br/>包含底部镜像与镜像法线"]
    Q --> K
    K --> INT["面积加权复数积分"]
    US --> INT
    INT --> DS["ΔH_surface"]
    M --> SDF["有符号距离：外正、内负"]
    X --> R["阵元—目标声路线段采样"]
    E --> R
    R --> F["有序 SDF / 软占据 / Fresnel 尺度特征"]
    SDF --> F
    F --> RD["声路复修正解码器"]
    G --> RD
    X --> H0["冻结无手 H0 + Q0 latent"]
    E --> H0
    H0 --> RD
    RD --> DR["ΔH_ray"]
    H0 --> SUM["复数相加"]
    DR --> SUM
    DS --> SUM
    SUM --> H["H_hat → phase = -arg(H_hat)"]
```

两条新增分支最后的复输出层均零初始化，因此初始总响应严格等于 H₀。
`has_hand=False` 时完全跳过几何分支，不需要提供手部输入。
混合 batch 可传每个场景的布尔标志，但仍需提供合法的占位几何与 SDF；不存在手的场景建议直接走无手接口。

## 2. 表面表示：保留局部结构、法线和尺度

从闭合网格按三角形面积分层抽样，输出：

| 输入 | 形状 | 约定 |
|---|---|---|
| points | B×P×3 | 世界坐标，米 |
| normals | B×P×3 | 朝向空气的单位法线 |
| areas | B×P | 平方米，正值，总和等于网格面积 |
| targets | B×T×3 | 世界坐标，米 |
| emitter centers | E×3 | 从冻结 H₀ 读取，固定顺序 |

法线必须随刚体旋转一起变化，不能只移动表面点。输入不再依赖隐含的 MANO 朝向约定；
MANO 仍可用于生成网格，但网络读取的是最终放置后的网格。
当前特征使用生成器的 `hand.vtk` 原生闭合表面，不把 BEM remesh 后的高密度面元直接作为神经网络点数。
因此它与 teacher 几何是对应的，但不是 teacher 离散算子的逐面元复制。

逐点原始特征为：

`[(s−面积质心)/0.1m, normal, z/0.1m, area/(0.1m)²]`，共 8 维。

中心化处理平移；保留世界高度 z，让网络感知到 z=0 挡板。
两层局部 kNN 消息传递，默认每点 16 个邻居，宽 64。
边特征包含相对位置、法线差、法线点积、距离/波长。
聚合与全局池化使用面积权重。它是欧氏邻域消息传递，不是沿网格拓扑的测地邻域。

该表示使目标附近的小片表面、手指间隙和法线方向直接影响输出，
而不是要求 MLP 从 58 个关节/形状参数自行恢复它们。
这是一项可验证的表示假设，不是已证明能改善精度的结论。

## 3. 表面传播分支：显式传播散射相位

为每个表面点 sⱼ 和阵元 e 预测复表面声压代理：

`U_hat[j,e] = gain[e] × exp(ik r_ej)/r_ej × Aθ(token_j, global_token, e→s_j)`。

输入包括入射方向、距离、方向与法线的点积、竖直方向余弦及传播相位的 sin/cos。
`Aθ` 输出两个有符号实数，形成复包络；没有正幅值或固定相位限制。
gain 是固定硬件校准增益，只乘一次。

随后用面积权重汇总到目标：

`ΔH_surface(x,e) = Σ_j area[j] × ∂G_h(x,s_j)/∂n_j × U_hat[j,e]`。

其中 `G(r)=exp(ikr)/(4πr)`，

`∂G(x,s)/∂n_s = exp(ikr)(1−ikr) ((x−s)·n_s)/(4πr³)`。

半空间核为真实表面与 z=0 镜像表面的和。
镜像必须同时变换位置 `s*=(sx,sy,−sz)` 和法线 `n*=(nx,ny,−nz)`。
该符号与当前 BEM 表示一致，已用法线方向有限差分核查。

尺寸关系：核为 1/m²，面积为 m²，表面声压为 1/m，因此散射响应仍为 1/m。
阵元→表面与表面→目标的快相位分别由显式传播项承担，
比所有残差统一套用阵元→目标直线相位更贴近散射路径。

U_hat 只依赖手部和阵元，不依赖目标，因此可以复用于多个目标。
代码提供 `encode_surface()` 和 `surface_density()` 以支持后续缓存；
**当前标准 forward 每次会重算这些量，尚未实现自动跨调用缓存**。

它没有执行 Burton–Miller 求解，也没有强制满足边界积分方程。
这是受表面积分启发的代理结构；不能将学习到的 U_hat 宣称为精确 BEM 表面解。

## 4. 声路分支：表达遮挡，但不硬切断声场

在每条阵元 e 到目标 x 的线段上采样 S=48 个等距区间中点。
从完整闭合网格或 SDF 体积读取有符号距离 d：外部为正、内部为负。

保留采样顺序，而非只使用一个“是否被遮挡”标志：

1. `tanh(d/λ)`：相对波长的边界距离。
2. `sigmoid(−d/(λ/4))`：连续软占据。
3. `tanh(d/rF)`：边界距离相对 Fresnel 尺度，
   `rF=sqrt(λ L t(1−t))`，其中 L 为声路长度。

另外输入软占据积分形成的有效穿入长度、最小距离、占据位置重心和总声路长度。
这些是描述符；软穿入长度不等于精确几何交线长度。
该 Fresnel 特征是尺度提示，不是完整绕射理论计算。

声路 latent 与全局表面 token、冻结 Q₀ 的投影、完整三维方向和相对目标坐标共同解码：

`ΔH_ray = gain[e] × exp(ik|x−e|)/|x−e| × Cθ(features)`。

没有把 `H0` 乘以二值可见性，也没有按“遮挡=0”删除阵元。
在 H₀ 方向性零点上，两个新增分支仍允许非零响应。

表面分支与声路分支共同拟合总响应，不能仅靠最终 H 标签唯一分离其贡献。
因此它们的输出是计算分量，不应解释为已经物理辨识出的“纯反射”和“纯绕射”。

## 5. 几何可微性与接口

两种 SDF 接入方式：

- `path_sdf_m`：B×T×E×S 的预计算网格 SDF。适合固定目标、固定手姿的参数训练，
  但对目标/手姿求导时，它不会贡献 SDF 路径的梯度。
- `sdf_sampler(ray_points)`：在前向时读取 SDF。附带的 `sample_sdf_volume()` 用 PyTorch
  三线性插值，支持目标坐标梯度；若手姿变换以张量作用于查询点，也能传回刚体位姿梯度。

三线性体积输入采用 B×1×Z×Y×X，查询点仍为 xyz；已测试轴顺序与解析梯度。
查询超出 SDF 体积会报错，不能用边界截断伪造外部距离。
对非刚性手部变形，固定 SDF 体积本身不会自动更新，必须使用可微重建/更新或另行定义几何导数。
kNN 邻居切换处也不是全局光滑；不能宣称此原型已满足完整姿态反演的连续可微性要求。

```python
from algorithm.training.no_hand_surrogate import load_no_hand_checkpoint
from algorithm.training.surface_hand_surrogate import SurfaceHandSurrogate

base = load_no_hand_checkpoint("outputs/no_hand_train_v1/best.pt", "cuda")
model = SurfaceHandSurrogate(base).cuda()

out = model(
    targets, points, normals, areas,
    path_sdf_m=ray_sdf,  # 或 sdf_sampler=一个可微采样函数；二者只能选一个
)
H, phase = out["response"], out["phase"]
H0 = model(targets, has_hand=False)["response"]
```

模型模块已实现 save metadata / load checkpoint 契约，
但 v3 尚无训练后的 checkpoint。旧版 v2 的 hand head 参数不能直接装入 v3。
保留同一份无手 checkpoint 是结构迁移的起点。

## 6. 分辨率与资源预算

默认 P=512 只用于结构原型与初步训练消融，**不表示表面积分已数值收敛**。
真实示例手面积约 0.04073 m²，P=512 的平均面积尺度约 8.9 mm，
而 40 kHz 波长约 8.58 mm；快速相位下这显然需要分辨率敏感性检查。
正式实验至少比较 P=512/1024/2048，并检查不同表面采样种子下输出是否稳定，
根据指标决定是否提高到 4096、采用更多积分点或分层表面表示。
不能在低分辨率积分下仅靠训练 loss 低就宣称物理精度达标。

S=48 是线段采样原型，可能漏掉薄结构或很短的相交段。
需要与 S=96 及精确网格交线的诊断结果比较；不要把采样占据称为精确射线追踪。
当前样本生成器直接向三角网格求距离，不用稀疏 512 点云近似 SDF。

当前复杂度：

- 局部图构建：实现用全点对距离，O(BP²)，图消息为 O(BPK)。
- 表面声压：O(BPE)，按阵元 32 个分块解码。
- 传播积分：O(BTPE)，目标按 32 个分块；不生成 B×T×E×P 的高维神经特征。
- 声路特征：O(BTES)。

分块降低前向临时张量大小，但训练反向仍可能保留各块激活；
**尚未测量训练峰值显存或实时帧率**。8 GB GPU 应先用单手小目标 batch，
在提升 P 前实测显存，必要时引入 activation checkpoint 或梯度累积。

全部 342,016 个既有目标若保存 E=256、S=48 的 float32 路径 SDF，
原始数组约 16.81 GB（15.66 GiB），不应默认把全部特征驻留 GPU。
优先按场景/批次读取；也可复用 articulation 坐标系的 SDF 体积，通过逆刚体变换在线采样。
后者需要严格覆盖所有查询范围并计入当前生成器的额外 z 平移。

预处理记录网格、目标、阵列哈希及采样 seed/P/S。更改手姿、目标、阵列顺序、采样规则或坐标单位，
都需要重新生成对应缓存。当前脚本提供单场景特征导出，尚未实现全数据集缓存调度器。

## 7. 训练与验收计划

本轮完成结构；训练应在以下固定协议下进行：

1. 继续冻结 H₀，以真实 `H_BEM` 监督总复响应。
2. 首先沿用 v2 第二轮的 `L = complex_NMSE + (1−eta)`，不同时搜索新结构和多组损失权重。
3. 对照 H₀、旧 MANO-MLP、仅声路、仅表面积分、表面＋声路，固定样本、优化步数和随机种子。
4. 检查法线、SDF、表面分辨率消融，确认收益来自局部几何信息；
   不允许将只记住训练 articulation 的改善当作泛化。
5. 记录均值、低分位、最差聚焦效率、complex NMSE、幅值和加权相位误差，
   沿用有手平均 eta 95% 的观察目标，同时要求相对 H₀ 的控制收益。

当前 train/validation 可继续用于结构开发。
先前 test_id 与未见姿态子集已被查看，后续不能再把它们称为全新的最终测试。
最终验收需新生成未被开发过程使用的手型/姿态来源，或明确标注对旧测试的重复评估性质。
仅重新随机切目标点或刚体变体不构成独立手姿测试。

## 8. 已完成验证与复现

| 检查 | 结果 |
|---|---|
| 带镜像法线的 Green 导数 vs 法向有限差分 | 通过 |
| 闭合立方体：SDF 内负外正、单位朝外法线、面积总量 | 通过 |
| 表面点排列不改变输出 | 通过 |
| 体积 SDF 的 xyz/zyx 对应、梯度及越界拒绝 | 通过 |
| 改变路径 SDF 能改变响应 | 通过 |
| 两个新增 head 可收到梯度、H₀ 无参数梯度 | 通过 |
| H₀ 为零时仍可产生散射、固定增益只乘一次 | 通过 |
| 模型重载一致性、原有两版回归测试 | 通过，共14项 |
| 真实手 geometry 000000 的前向与梯度连通性 | 通过 |
| 有手精度/聚焦效率 | 未训练，未评估 |

真实网格示例：512 表面点、总面积 0.0407316 m²、路径 SDF 范围 −9.90 至 108.06 mm；
输出形状 1×4×256，初始化严格等于 H₀，没有读取响应标签或执行优化器更新。

```powershell
& C:\Users\Admin\miniconda3\envs\srt\python.exe -m pytest tests/test_surface_hand_surrogate.py tests/test_staged_hand_surrogate.py tests/test_no_hand_surrogate.py -q
& C:\Users\Admin\miniconda3\envs\srt\python.exe scripts/hand_dataset/prepare_surface_hand_features.py --max-targets 4
& C:\Users\Admin\miniconda3\envs\srt\python.exe scripts/hand_dataset/verify_surface_hand_model.py
```

代码与产物：

- [模型](../src/algorithm/training/surface_hand_surrogate.py)
- [几何与 SDF 工具](../src/algorithm/training/surface_hand_geometry.py)
- [特征导出](../scripts/hand_dataset/prepare_surface_hand_features.py)
- [真实网格验证脚本](../scripts/hand_dataset/verify_surface_hand_model.py)
- [验证记录](../outputs/surface_hand_v3_features/model_verification.json)
- [真实场景特征](../outputs/surface_hand_v3_features/geometry_000000.npz)
- [特征元数据](../outputs/surface_hand_v3_features/geometry_000000.json)

实施记录：

- [x] 表面点、朝外法线、面积权重与路径 SDF 接口。
- [x] 局部消息传递、阵元条件表面声压及半空间传播积分。
- [x] 声路软占据/Fresnel 特征与复响应修正。
- [x] 冻结 H₀、零初始化、重载契约和回归测试。
- [x] 真实手部网格结构验证。
- [x] 接入批量训练数据读取与 v3 训练器、外置几何缓存和收敛监控。
- [ ] 独立训练的分辨率消融与新数据独立验收。

建议中文提交拆分（本轮未执行 Git commit）：
“新增手部表面与声路几何特征”、“实现表面积分与声路双分支响应模型”、
“补充分支物理验证与 v3 设计文档”。
