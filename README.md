# 从对局训练国际象棋 Transformer

用 Lichess 标准棋实战的着法、结果和可用的 Elo/时钟训练。不要引擎分数；训练不自对弈、不做树搜索。CPU 负责 PGN 解析、规则和离线 top-k 候选；**监督学习、TD 和 AWR 不会每个 batch 再解析 PGN**。

## 安装

在仓库根目录运行，建议使用独立虚拟环境。**单张 RTX PRO 6000 Blackwell 96 GB 的推荐实例镜像：PyTorch 2.8.0 + CUDA 12.8（cu128），Python 3.11 或 3.12**。若镜像已经配好 CUDA 版 PyTorch，不用重装；自己建环境时，可先用 `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128` 安装官方 GPU wheel。`nvidia-smi` 显示驱动支持的最高 CUDA 版本，`torch.version.cuda` 才是 PyTorch 的构建版本；不要把本地 CPU wheel 拷到 GPU 实例。

```bash
# 预装了 cu128 的实例直接激活镜像自带的 Python 环境；下面这行只用于新建环境：
# python3 -m venv .venv && source .venv/bin/activate
# 新建的环境先装上述 CUDA 版 PyTorch；仅本地 CPU 测试可跳过这一步。
python -m pip install -e '.[dev,log]'
python -m pytest -q
```

## 准备数据

```bash
# latest 读取官方 standard/list.txt；也可写 --month 2026-10 固定本次验收月份。
python -m offchess.fetch --month latest --games 512 --out data/raw/sample512.pgn.zst --max-bytes 2097152
python -m offchess.prepare --input data/raw/sample512.pgn.zst --out data/sample-v1 \
    --per-game 4 --seed 42 --shard-size 512 --workers 1
# 已有整月的官方 rated .pgn.zst 时直接流式读。先处理小段并按实机调整核数：
# python -m offchess.prepare --input /data/lichess_db_standard_rated_2026-10.pgn.zst \
#     --assume-rated --max-games 100000 --workers 8 --per-game 4 --seed 42 --out data/pilot100k
```

`fetch` 只读取凑够 N 盘所需的压缩前缀，写小文件及包含固定月、URL 和 SHA-256 的 `.provenance.json`；不是整月下载器。`prepare` 每盘分段随机取至多四个局面，按对局标识而非局面做约 8:1:1 划分，记录过滤统计和来源；每条记录内 `s` 和 `sn` 仍然是相邻的。`--assume-rated` 用于**已知为 rated** 的整库（锦标赛的 Event 不一定写 Rated）；官方 fetch 样本自动识别。五十步/重复可申诉和棋由实战记录反映，在候选推演中仅自动终局直接给分。仅作离线格式检查可用 `examples/mini.pgn`；它太小，不适合算指标。

目前预处理是 `python-chess` + 有界进程池，支持直接读 `.zst`；受限容器没有 POSIX 信号量时会警告并回退线程，是否为真多进程记录在 manifest 的 `worker_backend`。**未用十亿局面做压测**。**96 GB Blackwell 首训配置为 `configs/pro6000-100m.json`（14 层，宽 768，12 头，100,066,472 参数）。** 原基线 `configs/pro6000.json`（29,430,824 参数）保留作对照。`configs/tiny.json` 仅 34,152 参数，用来验证流程，不用来估正式棋力。

## 训练与验证

以下是可以直接缩放的**小样本**流程。一键复现：`TB=1 bash scripts/smoke-train.sh data/sample-v1 runs/my-first-smoke`（运行目录必须不存在，去掉 `TB=1` 不用安装 TensorBoard）。以下也给出分阶段命令。`--steps` 是优化器总更新次数，不是轮数。选独立且未使用过的运行目录；每段写 `last.pt`、`metrics.jsonl`，加 `--tensorboard` 则写 `tb/`。示例中 D 指向已预处理的数据目录。

```bash
D=data/sample-v1
P='python -m offchess.train'
$P bc      --data "$D" --out runs/bc      --config configs/tiny.json --steps 48 --batch-size 16 --seed 7 --device cpu
$P td      --data "$D" --out runs/td      --bc runs/bc --steps 16 --batch-size 16 --tau .7 --device cpu
$P awr     --data "$D" --out runs/awr     --bc runs/bc --td runs/td --steps 12 --batch-size 16 --device cpu
$P distill --data "$D" --out runs/distill --bc runs/bc --td runs/td --steps 8 --batch-size 8 \
           --top-k 4 --child-batch-size 32 --temperature .5 --device cpu
$P eval    --data "$D" --checkpoint runs/distill --split test --steps 1000 --device cpu
$P infer   --checkpoint runs/distill --moves 'e2e4 e7e5' --device cpu
```

- `bc` 学条件着法分布、WDL、对手回复、剩余半回合数、未来 4/8/16 个半回合的子力差。WDL 顺序固定为 **负、和、胜**，视角是行棋方。
- `td` 从 BC 初始化；真实相邻局面换手取负号，EMA 提供下一局面的数值，expectile 偏向观察到的较好走法。实战可信终点用结果，无可信结果的最后一步不做 TD。数值头不是精确最优胜率。
- `awr` 和 `distill` 是**并列的改进分支**，不是必须先后串行。前者按冻结价值老师估计的优势加权实战着法（批内标准化、上限 `--cap`，`--beta` 是温度，越小越偏重高优势）；后者取冻结 BC 的 top-k 合法着法加实战着法，批量评估子局面，只重分配候选原有的概率质量。推演时重建历史、换手交换条件，对规则终局用真值；不会把实战中一次认输套在假想着法上。
- `infer` 给出一个合法 UCI 着法及行棋方 WDL。可指定 `--fen` 和从该 FEN 开始的 `--moves`；单独的 FEN 没有此前重复历史。`distill` 和 `infer` 可指定 `--target-elo 2400` 同时设定双方 Elo；不建议超出训练数据的范围。
- `eval` 只接受同一数据 manifest 的 `val` 或 `test`；报告人类着法匹配率、WDL NLL、Brier、分箱校准等，无可信结果的局面只计入策略指标。每个阶段只用 `val` 调参，最终对照才看 `test`。可选战术评测（不上传、不用引擎）：

  ```bash
  python -m offchess.puzzles --puzzles /path/lichess_db_puzzle.csv.zst \
      --checkpoint runs/distill/last.pt --limit 1000 --device cpu
  ```

  先走题库 `Moves[0]`（对手着法），分别统计解题方第一步和整条参考线的精确匹配，不把等价但不同的走法算对。这不是实战 Elo。

## 上机、断点与成本

```bash
nvidia-smi
python -m offchess.probe --device cuda --config configs/pro6000-100m.json --batch-size 32 --warmup 2 --steps 10
# 用真实分片先做一段短试训，不要直接投整月。下列值是起点，不是对显存/吞吐的承诺：
python -m offchess.train bc --data data/sample-v1 --out runs/pro-pilot \
    --config configs/pro6000-100m.json --device cuda --amp bf16 --batch-size 32 \
    --steps 100 --save-every 25 --eval-every 50 --tensorboard
# 只在数据、预算、路径确认后扩大；续训时 --steps 是新的累计目标，不能换数据集：
python -m offchess.train bc --data data/sample-v1 --out runs/pro-pilot --resume --device cuda --steps 200
```

`--amp auto` 在支持的 CUDA 设备上用 BF16，否则为 FP32。合成 probe 不含 I/O、规则和重标注，正式吞吐看训练日志的 `positions_per_second`（含读分片/训练中重标注，不含存盘与评测）、`lr`、CUDA 显存峰值。每段 checkpoint 包含模型、训练配置、优化器、随机状态、分片读取位置、数据 manifest 哈希和父 checkpoint 身份；TD 还包含 EMA。续训必须使用相同分片；已给后续阶段当老师的 BC/TD 不要原地改，可以从旧 checkpoint 恢复到新 `--out`。数据、权重、虚拟环境均不进 Git，只加载可信的本地文件。

更多：[本次 512 盘实测结果](docs/smoke-2026-10.md) · [实验与棋力验收](docs/experiment.md) · [整月资源估算](docs/resource-plan.md) · [样本/模型接口](docs/contract.md) · [不中断训练的 3,000 万 → 8,000 万盘独立增量预处理](docs/production-suffix-2026-10.md)。

本地仓库不要求任何远程。需要搬运代码时在本仓库执行 `mkdir -p artifacts && git bundle create artifacts/chess-offline.bundle --all`，复制该文件到服务器后 `git clone /path/chess-offline.bundle chess-offline`。bundle 不含未跟踪的实战样本或训练产物，请在服务器按固定月份重新取样或单独迁移数据与 checkpoint。

For the production October 30M → 80M automatic BC handover, see [the boundary and recovery notes](docs/production-auto80-2026-10.md). This is a one-shot execution job, not a change to the original dataset or learning-rate schedule.
