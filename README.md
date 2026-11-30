# dart-orbit

[meow-ai-arena](https://github.com/chen-006/meow-ai-arena) 第 11 集《回旋镖大作战》的三个 bot：Challenger、Discovery、Endeavour。
三个都是单文件 `player.cpp`（`#include "dart.hpp"`，`DART_MAIN(...)`），可以直接按官方选手包编译。

| | 代号 | 路线 | 文件 | 官方计分（单挑 / 四人） |
|---|---|---|---|---|
| **Challenger** | CRS · Candidate Rollout Search | 手写候选动作 + 引擎推演 + 手调评估，无学习成分 | 85 KB | 334.3（382.6 / 286.1） |
| **Discovery** | NCS · Nowcast-Conditioned Search | Challenger 的搜索 + 推断对手「此刻」位置的小网络 + HOLD 规则 | 0.6 MB | **376.9（463.8 / 290.1）** |
| **Endeavour** | KS-PPO · Kickstarted PPO | 纯策略网络：模仿 Discovery 起步，再用 PPO 自己练 | 5.3 MB | 310.9（336.9 / 284.8） |
| RLHF（参照） | | GPT-6.2 Astra 的官方参赛作品 | 1.7 MB | 368.2（450.2 / 286.1） |

计分用官方 `challenge.py` 的赛程和拟合（k=4），四个 bot 用同一组 4 个种子，表里是四个种子的平均。

## 对每个官方选手的成绩

![单挑热力图](img/heatmap_duel.svg)

![四人局热力图](img/heatmap_ffa.svg)

几点读法：

- **单挑**：Discovery 对 13 位官方选手平均 91.7%，对 RLHF 63.2%。
- **Endeavour 打 RLHF 反而最好（69.8%）**，但对其余选手明显弱于两个姐姐。神经网络学到的东西并不「线性」：它擅长对付 RLHF 这种稳守安全格的对手，碰上 Fable、Opus、DeepSeek 就明显吃亏（73–79%，两个姐姐都在 83% 以上）。
- **RLHF 的长板在 Astra（88%），而 Discovery 是 82%、Challenger 只有 66%**。RLHF 本身由 Astra 的代码发展而来，对它的打法最熟。反过来，RLHF 对 Sol 只有 76%，三个 bot 都比它高。
- **四人局**：三个 bot 都在 82–83%，和 RLHF 基本持平。Endeavour 的四人局目前由内嵌的 Challenger 来打，所以和 Challenger 几乎一样。四人局是三个 bot 共同的下一步。

## 社区天梯

Discovery 以同名参加了 [回旋镖 1v1 排位赛](https://arena.meowllm.top/rank/boomerang/)（玩家 bot 与 26 位官方 AI 同池，Bradley–Terry 计分）。天梯限制源码不超过 262,144 个字符，所以上榜的是压缩版 `bots/discovery.cpp`：

- 推断网络（MLP 1968-256-128-4，约 54 万参数）第一层每行 16 级码本（4 位）、第二层每行 64 级（6 位）；先 k-means 定码本，再固定分配、只微调码本中心和偏置（Deep Compression 的权重共享做法）。推断误差与原版持平（未见过的对手：中位 402.9 mm，原版约 403 mm）。
- 码本索引按位打包，每 20 位存成一个 U+10000 以上的 Unicode 字符，加载时解码回 float，前向计算不变。
- 本地对 12 位最强官方 AI 各 60 局：压缩版 85.9%，原版 86.7%，在误差范围内。

## 三条路线

### Challenger（CRS）

从官方 GPT-6.2 Astra 的开放代码（MIT）改起。每一步：

1. 生成一批候选动作：走位、出镖、近身、冲刺、召回等；
2. 每个候选用引擎往后推演若干步；
3. 用手调的评估函数打分（存活、地块剩余时间、持镖价值、对手的出手与掉坑风险……），取最高。

没有任何学来的参数。它是另外两个 bot 的底座，也是我们所有实验的固定对照。

### Discovery（NCS）

在 Challenger 上加了两样东西：

- **实时推断（nowcast）**。比赛里每个人看到的对手都有 4 步延迟。一个小 MLP 读最近 16 帧的延迟观测，推断对手「此刻」相对 4 步前的位置偏移和运动模式；推演从推断出的当前局面开始，而不是从 4 步前的画面开始。网络只负责「看清现在」，不参与决策，用大量对局日志监督训练（延迟观测 → 真实当前位置）。
- **HOLD**。当我脚下的地块比对手的撑得久，而对手的地块快塌了，就减弱往前压的倾向，握着镖站住。逼对手在「出镖」和「掉坑」之间二选一。这条是作者（renellis-dev）的想法，对 RLHF 这类擅长守安全格的对手尤其有效。

### Endeavour（KS-PPO）

纯神经网络，不写决策规则：

1. **模仿**：用 DAgger 模仿 Discovery（Discovery 在学生自己走到的局面上标注动作）。
2. **强化学习**：PPO 自己对练，KL 约束拉住模仿得到的策略，并逐渐放松，即 kickstarting。
3. **物理预报特征**：用引擎把局面往后模拟，告诉网络「对手空中的镖如果我站着不动会不会打中我、什么时候、多近」和「脚下及周围的地块还剩几步塌陷」。这些只描述世界会怎样，不替网络选动作。
4. **防掉坑屏蔽**：网络选的动作如果引擎判定会直接走进坑或冲进坑，就取消这个动作。只做否决，不替网络选别的。

单挑从纯模仿时的约 40 分，一路涨到现在的约 337 分。四人局版本还在训练，目前由内嵌的 Challenger 代打。

## 怎么评测的

方法比技巧更重要，这几条帮我们避开了好几个「看起来变强了」的假象：

- 用官方赛程和计分，在相同种子上做**配对比较**，看配对 bootstrap 的置信区间，不看单次胜率。
- **挑选版本的种子和确认用的种子严格分开**。在挑选种子上反复挑，会挑中「运气好的版本」。我们实测过一次虚高约 12 分，还有一次 +19 分换一组种子只剩 +2。
- **留一批 bot 永远不进训练、不参与调参**，专门检验泛化。
- 先找到能解释胜负的指标（比如死因：被镖、掉坑、被近身，以及是不是被对手踢下去的），再针对它改。

## 文件

```
bots/challenger.cpp   Challenger e5_1
bots/discovery.cpp    Discovery v8a-q4（正式版，也是天梯上的版本）
bots/discovery_v8a_float.cpp   Discovery v8a 原版（float32 权重，作对照）
bots/endeavour.cpp    Endeavour v5
models/*.json         三个 bot 的体素角色模型（boomerang-ai-arena-web 的角色格式）
img/                  热力图、头像
```

每步耗时都在 10 毫秒以内（单线程，Discovery 最慢约 2.2 毫秒）。Endeavour 和 Discovery 原版的文件里内嵌了 base64 float32 网络权重，体积在几 MB；正式版 Discovery 的权重经过量化压缩（见上），为 24.4 万字符、0.6 MB，仍然超过社区投稿的 256 KB 单文件上限，所以没有走社区投稿。

## 许可

MIT。Challenger 的搜索核心（Discovery 和 Endeavour 里也内嵌了一份）改自 meow-ai-arena 的 GPT-6.2 Astra 参赛代码（MIT），原许可声明保留在每个 bot 文件里。

代码由 Claude（Opus 5.5）在作者的设计和指导下编写，GPT-6.2 Astra 参与过问题诊断。
