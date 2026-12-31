# Native Cognition · 第 361–380 课联合实验

这是一批相互衔接的实验。编号按研究问题组织，不能视作 20 次独立复现。项目独立运行，无旧仓库、外部预训练模型、网络服务或付费算力依赖。中文报告可离线打开，手机端不运行脚本时仍能看到核心表格。所有百分比均来自本批保存的输出。

## 先做核验

在解压根目录执行以下命令。只依赖 Python 和 NumPy。原环境为 CPython 3.12.16、NumPy 2.3.5、x86_64 CPU。不同环境的浮点计算可能有微小差异。

```bash
cd main
python check.py
python demo.py
python audit_history.py history replay_history
```

第一条命令执行九组检查，第二条读取已有权重演示规则推断，第三条在临时目录复跑旧代码并把新审计结果放进 replay_history。旧源文件会在直接启动时写入同目录的 CSV，请使用审计命令保护参照物。checks.txt 是本轮的核验记录。

## 从零训练与重新生成结果

在 main 目录执行。中间输出保留逐步 Brier 分数，建议预留 1 GB 磁盘与 2 GB 内存。每个完整输出目录应使用新名字，脚本不会覆盖原目录。同一版 Python 和 NumPy 下应优先比较数值与数组内容，归档时间等容器元数据可以不同。资源紧张时给训练与评估命令加 --workers 1。普通 Python 即可运行，无需手机本机执行。

```bash
python experiment.py work/trials
python learner.py work/fits
python evaluate.py work/trials work/fits work/neural
python collect.py work/trials work/neural work/evidence
python route.py work/fits work/followup
python supervision.py work/fits work/followup work/objectives
```

只重算主表可复制 evidence 到临时目录，再用 python collect.py 临时目录。这会重新生成临时目录里的 summary.json 和 fits.csv。对前三条命令同时加 --quick 可快速试走主流程，测试参数不能当作正式成绩。评估器中测试输入和真实规则只服务于生成带噪答复及离线计分。

## 课程索引

| 课号 | 对应研究问题 | 代码与依据 |
|---|---|---|
| 361 | 历史源码复跑与逐字节核对 | audit_history.py |
| 362 | 单独移除首次 A 观察过的测试输入 | audit_history.json |
| 363 | 环境编号及阶段长度隔离 | memory.py、check.py |
| 364 | 隔离固定 24 个输入，跨阶段不重复查询 | memory.py |
| 365 | 使用未知噪声的规则信息增益 | memory.py、直接枚举核对 |
| 366 | 同一噪声带、同一主动查询回放 | experiment.py |
| 367 | 多种窗口与遗忘速度 | evidence/summary.json |
| 368 | 旧规则记忆与新规则切换的联合分布 | memory.py |
| 369 | 关闭恢复机制及强制两规则的对照 | check.py、summary.json |
| 370 | 旧规则恢复、全新规则、稳定环境 | ABA、ABC、AAA |
| 371 | 从零训练 1,088 参数的共享规则评价器 | learner.py |
| 372 | 同参数的短窗口与累积对照 | fits/training.json |
| 373 | 切换节奏超出训练范围 | shiftABA、shiftABC |
| 374 | 题目落在原有候选集合以外 | outside |
| 375 | 冻结网络后扩展至 56 条规则 | evaluate.py |
| 376 | 将两个候选族分开评分 | route.py |
| 377 | 用后续实际反馈训练 193 参数选择器 | followup/training.json |
| 378 | 只更换监督答案的时刻 | supervision.py |
| 379 | 把主动问题换成均匀抽取的验证问题 | objectives/objectives.json |
| 380 | 独立复测、配对差分及局限 | check.py、报告 |

## 数据和复现细节

主实验由 15 个条件组成。常规 ABA、ABC、AAA 各 4 档噪声，另有候选范围外的 ABA 和两种时长改变的 ABA、ABC，后三项只测 20%。每格 10 个评测种子，每个 120 个任务。每次 36 条观察，前两段各自在 9 至 14 条中随机选，最后一段补足 36。变时长试验前两段为 4 至 8 条和 16 至 20 条。真实环境、边界、噪声和测试分数均不进入隐藏模型。模型知道候选族，窗口证据也可能间接反映经历长度。所有输入来自同一个 64 点空间，隔离是每条任务内部的隔离，跨任务重复是设计的一部分。

- evidence/metadata.json 列明 15 个场景的顺序、模型顺序、评测种子、形状、数据类型和 episodes.npz 的 SHA-256。
- evidence/episodes.npz 保留各条任务各步的答对个数，以及规则、噪声翻转、阶段长度、查询顺序。correct 轴依次为条件、评测种子、查询方式、模型实例、任务、步数。每步满分 24。selected 是各自主动时的输入编号。random 取 order 的前 36 项，replay 共用 pair 的 selected。order 最后 24 项始终只用于计分。brier 只保留各评测种子的七个均值。先按条件算配对差，再对任务求平均。数值相等的 0.5 预测按 1 计。
- evidence/summary.json 含各模型、七个时间点的准确率和 Brier 分数。full_minus_this 表示完整神经评价器减去对应方案的百分点及近似 95% 区间。另列 contrasts。fits.csv 按训练种子分列为独立记录。overall 表示每个任务 36 步均值，last4 表示第三阶段的第 4 步。
- fits 的 9 组模型由三种结构各训练三次得到。三种输入分别为多时间尺度、至多最近 8 条、只有累计值。模型数组按层存放，含线性权重与偏置，最后为 16 维打分向量。expanded 直接使用 full 权重，不额外训练。
- followup/routes.json、objectives/objectives.json 及其 NPZ 保存两个相互独立的 4,800 任务复测。correct 轴为规则族组合、方法、任务、时间。每个训练种子单独一份，三个种子复用测试任务。gate 或 weights 表示给新增多数判断族的权重。四种场景的真正目标均按 A、B、A 改变。O 表示来自原 36 条规则，N 表示来自新增 20 条多数判断。例如 OOO 中 A 和 B 仍是不同的旧族规则。门控训练和评测用不同的 10 个多数判断目标，但这 20 条候选从一开始都在可执行字典里。两次复测复用冻结评价器和相同训练历史，测试种子分别为 85110–85121 与 86110–86121。
- 训练时 gate 获得两组预测在已观察标签上的似然、它们的对数差和三种时间尺度的累计差、每组最高权重和权重平方和。时间 t 的状态用来预测下一条反馈，35 个训练对中只有两个跨越真正的切换点。监督对照共用输入历史与随机翻转。uniform 从当前尚未观察的 40 点查询池中抽一个探针，不改变历史。clean_now 额外获得模拟器的干净标签。它与 same_x、uniform_now 都需要模拟器能重放或提供对照反馈，不能按免费在线监督计费。
- 近似区间按独立任务差值计算，先平均同一任务上的模型种子，再以样本标准差除以任务数平方根并乘 1.96。第二次复测的四组等权结果按组内方差分层计算。固定训练权重、未做多重比较调整。不能代表所有可能训练种子的波动或开放世界表现。

## 并行研究

parallel_neural 目录保留 59,762 个神经参数的联合训练原型、18 个模型实例、训练日志和记忆选择器。这里的固定乘积特征、原始字节流及选择器与 main 的候选规则模型不同。阅读 FINDINGS.md 查看成败与限制。需从该子目录单独运行 python run.py demo。没有把两条线的分数合成统一能力分数。
