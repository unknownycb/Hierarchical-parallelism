# leap shared core

这是低层和高层共用的核心库，不属于旧的全量 LEAP 入口。

保留内容：

- LeWM checkpoint 加载；
- episode 划分、valid mask、proposal sample 构造；
- ActionProposal；
- LEAPSolver 基类；
- proposal 训练/保存/加载工具。

无物理状态 LEAP 位于 `low_level/`，分层规划位于 `long_eval/`。
