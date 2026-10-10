# Empirical Networks：独立零训练评估

本目录只使用既有 checkpoint 推断，不训练、不微调。原模型、动力学模拟器、
合成网络生成和 Eval 代码保持不变。本次修复未运行任何 Python、测试或实验命令。

## 输入与图预处理

默认原始边列表与处理后的图都位于 `empirical/data/graphs/`，保留
`--raw-dir` 和 `--graph-dir` 指定其他目录，不移动或修改原始文件。
只发现 CSV、TXT、TSV、edges、edgelist、MTX；NPZ、JSON、临时文件，以及
生成的 `*_node_mapping`、`*_statistics`、`*_node_index` 名称不会被当作原始网络。
文件名（不含扩展名，不区分大小写）对应以下网络之一，也支持同名网络
子目录中的唯一边列表；同名候选文件有歧义时明确报错：

`moreno`、`Celegans`、`email`、`Erdos972`、`soc-hamsterster`、`jazz`、
`NS_GC`、`road-minnesota`、`USAir97`、`yeast`。

读取与排序对照本机 `D:/Users/87323/C3Net/common/01_build_graph_base.py`，
独立实现，不依赖它的 `utils.py` 或 `project_config.py`：

- 文本边列表读取前两列，忽略属性。按参考实现检测分隔符、表头，
  跳过空行、`#` / `%` 注释及不足两列的行。
- 数值 token 先转 float，整数值转 int；`"01"`、`"1"`、`"1.0"`、
  `"1e0"` 合并为同一节点；其余 token 保留文本。整数节点按数值排序，
  其余节点按字符串排序。转换后的自环在入图前跳过，不加入只有自环的节点。
- MTX 使用 `scipy.io.mmread()`，排除零值及对角线条目，支持稀疏与稠密矩阵；
  使用其零起始行/列索引，不补充未出现在有效边中的节点。
- 保持无向无权、合并重复边及提取 LCC。并列最大分量与参考实现一样
  取遍历到的第一个分量。按稳定节点顺序编号，不采样、截断或补充节点。

`source_num_nodes` 是排除自环后的原图节点数；`num_nodes` 是 LCC 节点数。
`source_node_ids` 保存源节点顺序，`lcc_source_nodes` 指向该顺序；
`original_node_ids` 保存转换后的原始节点 ID 文本，与最终矩阵行列对应，
`node_permutation` 为 int64 恒等排列。等价数值 ID 合并后使用统一 ID。
图、双向映射及统计保存为 `<network>.npz`、
`<network>_node_mapping.json`、`<network>_statistics.json`。
统计包含原图/LCC 节点和边数、平均度、最大度、密度、度方差、
LCC 平均聚类系数及原图连通分量数。Celegans 参考值是 LCC 297 节点、
2148 条无向边；本次没有实际运行核对。

## 数据与模型协议

每张网络一个 NPZ，原 Dataset 展开四种动力学；只使用 `test_empirical`，
manifest 位于各数据目录的 `manifests/iid_all_families.json`。

离散数据使用 `large_discrete_v1`，复用 `generate_dynamics_data()`，保持
Threshold/Voter/SIS/Ising 的参数分布、条件数、更新规则和完整条件池。
原加载器从每侧池选取 100 条独立 rollout，每条 10 次转移，
共 1000 observations，模型输入 float32 `[100,N,11,1]` 二值状态。
Threshold/SIS/Ising 的原存储池每侧 102 条，不另改抽样协议。

连续数据使用 `large_continuous_v1`，从离散 NPZ 复制图与节点映射，
复用 `generate_continuous_dynamics_data()`，保持 Spring/MMK/Kuramoto/CML
参数和积分设置，保存 float32 `[200,11,N,C]`。Spring 为 4 通道，其余
为 1 通道。原加载器负责 delta 标准化、人工 t0 和补齐 4 通道；
query 动力学预测复用 `load_query_dynamics()`，按 Support 统计标准化
当前状态与下一步 delta。数值异常报告网络、动力学及原始异常，不调整参数。

非适用合成字段保留 int64(-1)：`target_mean_degree`、`graph_seed`、
`permutation_seed`、`ba_attachment_edges`、`graph_generation_attempt`；
`ws_rewiring_probability` 为 float64(NaN)，`wl_hash` 为 `not_applicable`。
真实统计直接计算。没有训练、验证或 paired-scale 划分。

缓存与 Eval 保持现有实现。初始化只使用 Support，K=10/15/20，
`WINDOW_BATCH_SIZES={10:48,15:40,20:28}`，1000 observations，
`initial_logits=(z10+z15+z20)/3`。离散/连续分别使用对应 frozen initializer
及缓存协议；已有缓存需通过原校验、网络名、样本/核文件身份及种子额外校验。
损坏或不匹配缓存报错，不覆盖。文件身份仅用于校验，不进入模型输入。

离散 Eval 接受 `large_discrete_markov_gcn_pretrained_bounded_alpha_prior_v4`，
连续接受 `large_continuous_pairwise_markov_delta_prior_v4`，保留原 checkpoint
版本/配置校验、strict 参数加载、`eval()` 与 `torch.no_grad()`。
预计算与 Eval 的 `--kernel-checkpoint` 必须对应原训练实验且相同。

## 实际执行顺序

从 RESCENE 根目录执行。以下命令仅供以后运行，本次未执行；
`cuda:0` 可替换为其他 GPU 或 `cpu`。

先生成 Celegans，再在相同目录用相同 seed 补齐其余九张网络：

```powershell
python empirical/generate_discrete.py --network Celegans --raw-dir empirical/data/graphs --graph-dir empirical/data/graphs --output-dir empirical/data/discrete
python empirical/generate_discrete.py --resume --raw-dir empirical/data/graphs --graph-dir empirical/data/graphs --output-dir empirical/data/discrete
```

连续数据直接复用离散图。可先生成 Celegans，再补齐离散 manifest 中的网络：

```powershell
python empirical/generate_continuous.py --network Celegans --source-dir empirical/data/discrete --output-dir empirical/data/continuous
python empirical/generate_continuous.py --resume --source-dir empirical/data/discrete --output-dir empirical/data/continuous
```

第一次直接处理全部网络可省略 `--network Celegans`。
两个生成器也支持 `--resume --network <name>`，仅补齐指定网络，同时保留
其他已完成记录。默认 seed 为离散 2026083102、连续 2026090302，可用
`--seed` 指定；恢复必须沿用相同 seed。固定十网络顺序预先分配种子，
单网络、全网络和恢复生成时，对应网络的参数/轨迹种子一致。

分别预计算两种缓存，可添加 `--network Celegans` 先单独处理，之后省略
该参数补齐其余网络；已有缓存校验后复用：

```powershell
python empirical/precompute.py --mode discrete --data-root empirical/data/discrete --cache-root empirical/cache/discrete --kernel-checkpoint runs/small_structural_obs1000/best.pt --device cuda:0
python empirical/precompute.py --mode continuous --data-root empirical/data/continuous --cache-root empirical/cache/continuous --kernel-checkpoint runs/small_structural_continuous_obs1000/best.pt --device cuda:0
```

单独评估 Celegans，数据/缓存共用，结果单独保存：

```powershell
python empirical/evaluate_discrete.py --network Celegans --data-root empirical/data/discrete --cache-root empirical/cache/discrete --checkpoint runs/large_discrete_prior/bounded_alpha4_lambda_1e-2/best.pt --kernel-checkpoint runs/small_structural_obs1000/best.pt --output-dir empirical/results/discrete/celegans_only --device cuda:0 --save-predictions
python empirical/evaluate_continuous.py --network Celegans --data-root empirical/data/continuous --cache-root empirical/cache/continuous --checkpoint runs/large_continuous_prior_1e-3/best.pt --kernel-checkpoint runs/small_structural_continuous_obs1000/best.pt --output-dir empirical/results/continuous/celegans_only --device cuda:0 --save-predictions
```

评估 manifest 中全部已完成网络（没有节点规模过滤）：

```powershell
python empirical/evaluate_discrete.py --data-root empirical/data/discrete --cache-root empirical/cache/discrete --checkpoint runs/large_discrete_prior/bounded_alpha4_lambda_1e-2/best.pt --kernel-checkpoint runs/small_structural_obs1000/best.pt --output-dir empirical/results/discrete/full --device cuda:0 --save-predictions
python empirical/evaluate_continuous.py --data-root empirical/data/continuous --cache-root empirical/cache/continuous --checkpoint runs/large_continuous_prior_1e-3/best.pt --kernel-checkpoint runs/small_structural_continuous_obs1000/best.pt --output-dir empirical/results/continuous/full --device cuda:0 --save-predictions
```

## 恢复与保存位置

离散/连续数据分别保存在
`empirical/data/<mode>/test_empirical/empirical/<network>.npz`；
各自的 manifest 和 `dataset_summary.json` 每完成一张网络后更新。
恢复读取并校验全部已有正式 NPZ，包括网络名、版本、全局/网络种子、
图拓扑与映射、主要参数、轨迹 dtype/形状、Support/Query 池及完整 ZIP 内容。
离散样本与当前原始图比较，连续样本与当前离散源图比较。
损坏、不完整或配置不符的数据明确报错，不静默跳过、覆盖或删除。

NPZ 在同目录临时文件写完并关闭后原子发布，JSON 也使用同目录临时文件
原子写入。如果正式 NPZ 已发布但索引尚未更新，`--resume` 会校验并补回
索引。缺失的图映射/统计文件在图校验通过后补写。两个索引逐文件更新，
恢复允许有效索引暂时落后于正式样本，不把损坏 JSON 当作可用索引。
遗留 `.tmp` 不被扫描、不自动清理。不要在同一输出目录并发运行多个生成进程。
未使用 `--resume` 时，已有生成内容明确报错。

缓存位于
`empirical/cache/<mode>/test_empirical/empirical/<network>/<dynamics>.pt`；
结果位于命令指定的 `empirical/results/<mode>/celegans_only/` 或 `full/`。
Eval 结果目录必须为空，重复评估请指定新的 `--output-dir`。
Git 忽略离散/连续数据、缓存、结果及图目录中的生成 NPZ、映射、统计和临时
文件，原始 CSV/TXT 等边列表不被忽略。旧数据若与修正后的预处理不一致，
恢复会报错；不会自动迁移或覆盖，另选输出及图目录即可保留旧实验。

## 结果与计算成本

输出 `per_sample.csv`、`by_network.csv`、`by_dynamics.csv`、
`summary.json`、`config.json`。保留 `initial_*` / `refined_*` 命名。
`--save-predictions` 写入 `predictions/<network>_<dynamics>.npz`，
保存 initial/refined 软邻接矩阵与原始节点 ID。

结构指标沿用原 Eval，在每网络的无向无自环上三角独立计算 AP、
PR-AUC、ROC-AUC、F1、Jaccard、F1@|E|、Jaccard@|E|、Top-|E| overlap、
真实与预测密度。先平均每网络的四种动力学，再等权平均网络，
`by_dynamics` 跨网络等权平均，不合并不同网络的节点对。
未定义指标按原逻辑使用 null/空值并排除。
离散保留 BCE、accuracy、F1、AP、ROC-AUC 与改进量；
连续保留 MSE、RMSE、MAE、R²、Pearson r 与改进量。
离散阈值从 checkpoint 的 `configuration.validation_initial_threshold` /
`configuration.validation_refined_threshold` 读取，连续从顶层同名字段读取。
真实邻接仅在推断结束后计算结构指标；真实边数只用于 Top-|E| 诊断，
不提供给初始化、refiner 或动力学模型，不重新选择阈值。

图规模不受 500/1000 上限限制；K=20 要求 LCC 至少 20 节点。
Email（1133）、Soc-Hamster（2000）、Yeast（2375）、Minnesota（2640）、
Erdos972（4680）的全节点对初始化可能耗时较长。保留原窗口构造、
K=10/15/20 和 batch sizes，不采样、截断或使用近似方法。
refiner 的节点对隐层张量也具有较高显存成本：默认 64 维 float32
pair embedding 在 N=4680 时单个张量约 5.6 GB，尚未计入其他张量。
可用 `--network` 按规模逐张运行，不擅自修改原模型算法。

本次只做静态源码核对。实际拓扑与参考项目输出是否一致、断点恢复的磁盘
行为、checkpoint 兼容性、数值模拟及大网络耗时/显存，仍需以后实际运行确认。
# SwanLab 完整指标与研究图

两个 Eval 都支持 `--swanlab-mode online|offline|local|disabled`（默认 `online`，自动记录指标与图表）、
`--swanlab-project`（默认 `RESCENE`）和 `--swanlab-experiment-name`。
默认启用，需要环境中已有 `swanlab` 和 `matplotlib`；使用 `--swanlab-mode disabled`
可显式关闭，此时不会导入这两个包，也不会生成图片。
日志在结果目录的 `swanlog/`，图片在 `figures/`。原有 CSV/JSON 始终保存；
SwanLab 上传在这些结果保存后进行，不重新执行推断。

以下是实际可用的命令，仅供以后执行，本次没有执行。结果目录必须为空。
数据根目录、缓存目录、checkpoint 与 kernel checkpoint 使用上文相同默认值。

```powershell
# 单网络：四种离散 / 四种连续动力学分别记录
python empirical/evaluate_discrete.py --network Celegans --device cuda:0 --output-dir empirical/results/discrete/celegans_swanlab --swanlab-mode online --swanlab-project RESCENE --swanlab-experiment-name empirical-discrete-Celegans
python empirical/evaluate_continuous.py --network Celegans --device cuda:0 --output-dir empirical/results/continuous/celegans_swanlab --swanlab-mode online --swanlab-project RESCENE --swanlab-experiment-name empirical-continuous-Celegans

# 全部已生成网络：manifest 完整时包含十网络
python empirical/evaluate_discrete.py --device cuda:0 --output-dir empirical/results/discrete/all_swanlab --swanlab-mode online --swanlab-project RESCENE --swanlab-experiment-name empirical-discrete-all
python empirical/evaluate_continuous.py --device cuda:0 --output-dir empirical/results/continuous/all_swanlab --swanlab-mode online --swanlab-project RESCENE --swanlab-experiment-name empirical-continuous-all
```

`online` 可改成 `offline` 或 `local`；`--save-predictions` 仍独立控制软邻接矩阵 NPZ 保存。
仅标量日志和下述真实结果图进入 SwanLab，没有占位数据。

完整基础指标目录如下（花括号表示每个组合均记录）：

| 类别 | SwanLab 命名空间 / 指标 |
| --- | --- |
| 结构两阶段与 Delta | `structure/{initial,refined,delta}/{average_precision,pr_auc,roc_auc,f1,jaccard,f1_at_true_edges,jaccard_at_true_edges,top_e_overlap,true_density,predicted_density}` |
| 两阶段阈值 | `structure/{initial,refined}/selected_threshold`，对应 CSV 的 `initial_selected_threshold`、`refined_selected_threshold` |
| 校正参数 | `refiner/{alpha,delta_log_degree,degree_scale,calibration_bias,initial_mean_soft_degree,target_mean_soft_degree,refined_mean_soft_degree}` |
| 离散两阶段与 Delta | `dynamics/{initial,refined,delta}/{bce,accuracy,f1,average_precision,roc_auc}` |
| 离散相对改进 | `dynamics/relative_improvement/bce` |
| 离散兼容字段 | `dynamics/legacy/dynamics_bce`、`dynamics/legacy/next_step_accuracy` |
| 连续两阶段与 Delta | `dynamics/{initial,refined,delta}/{mse,rmse,mae,r2,pearson_r}` |
| 连续相对改进 | `dynamics/relative_improvement/mse` |
| 连续兼容字段 | `dynamics/legacy/dynamics_mse` |

CSV 保留原始 `initial_*` / `refined_*` 名称，新增结构 `delta_<metric>` 和连续
`dynamics_{rmse,mae,r2,pearson_r}_delta`。离散所有已有 Delta 与兼容字段保留。
Delta 一律为 Refined − Initial；BCE/MSE 相对改进保持 `(Initial−Refined)/Initial`
及原有分母保护。连续动力学按原 Eval 的真实通道，在 Support 标准化的 next-delta
空间计算 one-step prediction 指标，不跨动力学统一物理量。

每个样本除公共标量命名空间外，还记录到
`per_sample/<network>/<dynamics>/...`，避免身份混淆。
公共标量的 step 仅是评估样本序号；run config 的 `sample_index` 列出对应网络与动力学，
这不是训练收敛曲线。宏平均独立记录到：

- `summary/by_network/<network>/...`
- `summary/by_dynamics/<dynamics>/...`
- `summary/overall/...`
- 保留 `summary/by_graph_family/empirical/...`。

它们直接使用 `by_network.csv`、`by_dynamics.csv` 和 `summary.json` 同一份统计。
整体先按网络内动力学平均，再对网络等权平均；不同节点数的节点对不混合。
离散与连续各自独立 run，不将 BCE 与 MSE 混合平均。

None、NaN、Inf 的指标统一保存为 JSON null / CSV 空值，SwanLab 不上传该指标的数值，
但上传 `valid_sample_count/<metric namespace>`。单样本 CSV 有
`<field>_valid_count`，汇总有 `valid_sample_count.<field>_count`；
跨网络宏平均另有 `valid_network_count.<field>_count`，SwanLab 对应
`valid_network_count/<metric namespace>`。有效数量为零时数值仍为空，不替换成零。
`sample_count`、`network_count` 及连续 Eval 原有 `roc_auc_defined_sample_count` 也记录。

六类结构研究图均实现，离散与连续分开生成：

1. 网络 × 动力学 Refined AP 热力图。
2. 网络 × 动力学 ΔAP 热力图，零点居中的双色映射。
3. 按网络的 Initial/Refined AP 分组柱状图，叠加真实边密度随机基准。
4. N、平均度、边密度与 Refined AP、AP − edge density 的散点图。
5. Celegans、jazz、USAir97 的各动力学 Initial/Refined PR 曲线，标注随机基准。
6. 相同代表性网络的真实二值邻接、Initial/Refined 软邻接矩阵并排对比，使用相同节点顺序。

新增动力学研究图：

- 离散 BCE、Accuracy 热力图；连续 MSE、R² 热力图。
- BCE / MSE Relative Improvement 热力图，正负值区分。
- 按动力学分组的 Initial/Refined 比较：离散 BCE、Accuracy、F1、AP、ROC-AUC；
  连续 MSE、RMSE、MAE、R²、Pearson r。

热力图只显示实际评估的网络，列顺序保持各模式的四种动力学；缺失单元格显示 N/A。
PR 与矩阵图只针对本次确实评估到的代表性网络，从当前推断张量生成。
没有额外的长时间自由演化预测，也没有再次调用模型。
本次仅静态核对：SwanLab 安装版本、实际上传/显示效果、Matplotlib 渲染和 checkpoint
运行兼容性仍需用户以后实际执行确认。
