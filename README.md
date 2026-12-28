# S-Diff 在 ReChorus 上的复现与对比实验

机器学习课程项目，第 28 组。我们用训练期交互预测下一批留出物品在固定候选集中的位置。主实验包含 3 个模型 × 2 个数据集 × 3 个随机种子，共 18 次。另有 6 次 S-Diff 等强度对照实验。主表只使用按频率加噪的 S-Diff。

## 测试结果

每项为 3 个种子的算术平均值 ± 样本标准差。分数越高越好。

| 数据集 | 模型 | HR@10 | NDCG@10 |
|---|---|---:|---:|
| MovieLens-1M | BPRMF | 0.5473 ± 0.0070 | 0.3129 ± 0.0046 |
| MovieLens-1M | NeuMF | 0.5435 ± 0.0106 | 0.3050 ± 0.0066 |
| MovieLens-1M | S-Diff | 0.5268 ± 0.0046 | 0.3021 ± 0.0034 |
| Amazon Grocery | BPRMF | 0.4269 ± 0.0037 | 0.2530 ± 0.0003 |
| Amazon Grocery | NeuMF | 0.4076 ± 0.0037 | 0.2377 ± 0.0023 |
| Amazon Grocery | S-Diff | 0.4303 ± 0.0020 | 0.2479 ± 0.0006 |

## 快速复现

解压后进入含 `run.py` 的项目根目录。建议使用独立 Python 环境。实测为 Windows x64、Intel Core Ultra 7 258V、Python 3.14.5、PyTorch 2.14.1+cpu。依赖版本见 `environment.txt`，安装范围见 `requirements.txt`。运行时不要启用 Python 的 -O 选项，校验程序使用断言。

```bash
python -m pip install -r requirements.txt
python prepare.py
```

数据由脚本从原始来源下载，首次需要联网。若下载受限，可将原始 ml-1m.zip 放入 data，并把固定版本 ReChorus 的三个 Grocery CSV 放入 data/Grocery_and_Gourmet_Food。prepare.py 会重建 data/ML_1MTOPK，检查候选和六个文件的 SHA-256 指纹。请在项目独立目录执行。若指纹不符，先检查输入文件和依赖，不要直接修改参考指纹。

**从完整实验包复验**。下列命令只加载既有权重，更新 audit 和 results 中的复核文件，无需重新训练。

```bash
python reproduce.py --check-only
```

**从源码重新训练**。在不含 runs 的新目录执行下列命令。脚本按种子完成 12 次基线训练、6 次 S-Diff 主实验和 6 次等强度对照，再复核并生成全部表格。--jobs 控制基线并行数，可设为 1 至 4。内存紧张时选 1。已有完整日志和权重的组合会跳过，已有权重但日志不完整时会中止，以免覆盖进度。若要从头复跑某组，请在新副本中运行。

```bash
python reproduce.py --jobs 2
```

**分步运行**。以下命令按需要选用。前四条为单次训练示例。第 5 条只调度全部基线，第 6 至 8 条分别复验两类模型、从逐条排名生成对比表。最后一条只需完整 audit、日志、权重及校验通过的数据。

```bash
python run.py ML_1MTOPK --model BPRMF --seed 0
python run.py Grocery_and_Gourmet_Food --model NeuMF --seed 0
python run.py ML_1MTOPK --seed 0
python run.py ML_1MTOPK --schedule uniform --seed 0
python baselines.py --jobs 2
python audit_sdiff.py
python audit_baselines.py
python compare.py
```

单独重载某一份权重可在相应 run.py 命令后附加 `--mode check`。快速检查入口可加 `--mode smoke`，只训练一轮并写入独立的 smoke 文件夹。模型权重请仅使用可信本地文件。

## 统一实验条件

- MovieLens-1M 从评分至少 4 的交互出发，迭代执行 5-core。按 UTC+8 自然日跨度的 80% 和 90% 划分，只保留训练中已出现的用户与物品。固定候选负采样种子为验证 1、测试 2。训练、验证、测试分别有 568761、2562、2874 行。测试集覆盖 226 个用户。
- Grocery 使用 ReChorus 原始的 Grocery_and_Gourmet_Food，三部分分别为 121892、14681、14681 行。验证和测试分别有 6336、6363 条记录含重复负例，保留原有顺序和重复项。训练没有见过的 170 条测试目标也保留。没有混用早期留一法实验中的候选集、权重或成绩。
- 每行的第一个物品是正例，后接 99 个固定的负例位置。并列时将正例放在并列末位。每行先计算命中指示值与对数折扣，再按行平均。HR@10 表示正例进入前十的比例，NDCG@10 为命中时的 1/log2(1+名次)，其余记 0。两项均为采样评测，不直接与原文数值比较。
- 训练种子为 0、1、2。三个模型均使用 Adam、零权重衰减、最多 60 轮、ReChorus early_stop=10，按验证集 NDCG@10 选模。验证和测试批量为 256，test_all=0。旧版 S-Diff 部分日志含训练前诊断，未用于选模。成绩均由最佳权重重新加载核验。
- BPRMF 和 NeuMF 均用 64 维嵌入、学习率 0.001、批量 256，每个训练正例随机抽一个未在该用户训练历史中出现的物品。NeuMF 的 MLP 为 [64]，dropout 为 0。两者都用 GeneralModel 的成对排序损失。PairRunner 以布尔表进行批量拒绝采样，采用 CPU fused Adam，按批收集样本，复用 BaseRunner 的早停与评测。批量采样会改变随机数的消耗顺序。复现实验须沿用本项目入口。
- S-Diff 的谱维数为 200，信号保留下限为 0.05，噪声标准差上限为 0.5。每轮每位训练用户采样一次，遮蔽约一半历史，无条件训练概率为 0.02。去噪器采用两层 256 单元 SiLU 及 32 维时间编码。批量 100，学习率 0.0001。推理 5 步，无条件预测权重 0.02，推理种子为训练种子加 10000。uniform 在每个时刻将各方向的两个系数分别替换为均方根。原 S-Diff 种子 0 用 4 个计算线程，另两次用 2 个，整合版入口默认 S-Diff 为 2 个，基线为 1 个。不同数值库或线程配置可能造成细微差异。

## 结果索引

| 路径 | 内容 |
|---|---|
| results/six_group_comparison.csv | 报告中三模型、两数据集的六行汇总 |
| results/all_runs.csv | 24 次独立训练的种子、最佳轮次、命中数、验证与测试指标、权重指纹 |
| results/baseline_results.csv | 本次重跑的 12 次基线成绩 |
| results/ablation.csv | S-Diff 两种加噪方式的配对汇总 |
| results/sdiff_changes.csv | 对各指标最佳基线、等强度对照的绝对差、相对变化百分比与分种子胜出次数 |
| results/rank_bands.csv | 每次训练在第 1、前 3、第 4 至 10、前 10 名命中的记录数 |
| results/sensitivity.csv | 每用户等权、训练期已见与未见目标分组指标 |
| results/data_statistics.csv、results/splits.json | 数据规模、时间检查与数据指纹 |
| runs/seedN | 每次训练日志和最佳模型 .pt，完整包保留权重 |
| audit/seedN | 最佳权重复验记录和测试正例名次，按 BaseReader 的 user_id、time 顺序 |
| results/summary.csv、mean_sd.csv、grocery_targets.csv | 仅限 S-Diff 及等强度对照的细表 |

## 实现与来源

成员 A 负责谱图构建、条件去噪、S-Diff 的实现及配对消融。成员 B 负责两条基线、数据预处理与评测方案、实验分析初稿。整合时统一使用 A 版数据重新训练两条基线，并复核三模型成绩。

- [Xia 等，S-Diff，WSDM 2025](https://doi.org/10.1145/3701551.3703490)，参见[论文第 3、4 节](https://arxiv.org/html/2501.00384v1)。
- [ReChorus 固定版本](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5)，保留其 MIT 许可证。BPRMF、NeuMF 位于 src/models/general。新增 SDiff.py、src/helpers/SDiffRunner.py 和 PairRunner.py。src/main.py 接入训练器，独立运行时跳过共享缓存。
- [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) 及 [Grocery 数据](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food)按各自来源条款使用。仓库版不附数据和模型权重。

