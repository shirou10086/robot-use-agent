# Robot-Use Agent：从连续轨迹到程序化动作表征

> 研究讨论纪要与 Proposal 大纲 | 2026-12-15  
> 关键词：EgoDex、Trajectory-to-Program、Code-as-Policy、Robot-Use Agent（RUA）、数据多样性、信息瓶颈、符号机制、Agentic Post-training

## 0. 核心观点（TL;DR）

**机器人操作或许不应仅被建模为高维连续轨迹的预测问题，还可以被建模为可执行程序的生成与闭环交互问题。**

传统 VLA 的轨迹监督直接描述“机器人如何运动”，但未必是最适合学习“为什么采取该动作、要改变什么世界状态以及何时应该调整策略”的监督载体。

研究目标：利用现有 Ego 数据及机器人重定向轨迹，合成与真实机器人 SDK 对齐、可执行、可验证的程序化监督数据，训练具备视觉理解、代码生成、工具调用、状态反馈与纠错能力的 RUA，并比较其与轨迹式监督在抽象决策、样本效率与泛化上的差异。

核心科学问题不是“能否把轨迹翻译成代码”，而是：

> 在同一批操作经验、同等监督信息与可比执行能力下，程序化动作表征是否能降低任务无关的运动变异带来的学习负担，并提高模型形成可复用抽象操作规则的效率？

这仍是待检验的假设，而非已被证明的结论。

---

## 1. Motivation：为什么值得重新审视轨迹表征？

### 1.1 CUA → RUA 的能力迁移

Skydive 等 Computer-Use Agent（CUA）能够通过视觉反馈和界面交互完成复杂任务。机器人同样可以暴露一个可观测、可执行、可反馈的接口：

- CUA：截图 → 判断状态 → 点击/输入 → 观察结果 → 纠错；
- RUA：相机观测 → 判断物理状态 → 调用运动 SDK → 观察结果 → 纠错。

近期公开的 Skydive 机械臂演示以及 VIA 工作说明，合适的控制接口可以让通用 Agent 在一定范围内零样本操作机器人。**它们支持能力迁移的可行性，但不能据此推出通用精细操作已解决。**

### 1.2 轨迹可能存在的三个表征问题

1. **一对多（运动冗余）**：同一个抓取目标可以从不同方向接近，产生大量不同的运动轨迹。
2. **多对一（语义混叠）**：两条几何相似的运动，可能分别是在拿可乐和打开门；轨迹自身不一定包含充分的对象、目标及接触语义。
3. **运动多样性和决策多样性不等价**：增加同一任务的不同轨迹，不必然增加操作规则、因果结构或任务组合的覆盖。

从“压缩与智能”的角度，语言与代码提供显式的规则组合、变量绑定与结构复用；这使它们可能成为更适合 Agent 学习的动作抽象。但连续轨迹具有高频几何与接触信息，不能笼统认定它是无效表征。

### 1.3 为什么考虑代码？

- 代码可包含操作参数、循环、条件分支、函数复用与异常处理；
- 代码能把感知、决策和状态反馈放在同一可执行语境；
- 代码模型已有编程先验，可能更容易迁移到 SDK 操作；
- 可执行程序天然支持运行时验证及 RLVR；
- 在不同本体提供等价接口的情况下，程序结构可能被复用。

**注意：** 代码的优势不来自将坐标包装成 Python 文本。如果逐帧生成 SDK 调用，实际上仍主要是轨迹序列化；真正的区别是抽象、语义、闭环与组合能力。代码先验也属于额外先验，必须与表征本身的优势拆开验证。

## 2. Related Work：本研究的位置

| 工作 | 已验证或提出的方向 | 与本课题的关系 |
|---|---|---|
| [Skydive（OpenAI, 2026）](https://openai.com/index/meet-skydive/) | 高速视觉界面交互 | 启发 CUA/RUA 的共同任务结构 |
| [VIA（2026）](https://arxiv.org/abs/2607.11119) | 通过可交互视觉界面与低层工具，使用通用 Agent 零样本控制机器人 | 验证 Agent 控制接口的可行性 |
| [RoboPro（2025）](https://arxiv.org/abs/2501.04268) | Video2Code：从 DROID 视频提取自然语言操作计划，再利用 API 定义生成代码；约 11.5 万条训练数据 | 直接的代码数据合成基线；以视频语义为主，而非精确轨迹约束 |
| [Demo2Skill（2026）](https://arxiv.org/abs/2611.39453) | 将人类 Ego 视频转为可执行轨迹与可复用技能 | Ego 数据转为可调用技能的直接相关工作 |
| [RAPID（2026）](https://arxiv.org/abs/2609.30249) | 从视觉示范合成、执行验证和修正对象中心的机器人程序 | 程序归纳及场景泛化的重要竞争基线 |
| [Demo2Code（NeurIPS 2023）](https://portal.cs.cornell.edu/demo2code/) | 示范 → 任务规范 → 可执行代码 | 程序化 Learning from Demonstration 的早期相关工作 |
| [CaPtain（2026）](https://arxiv.org/abs/2610.40799)、[EmbodyAgent（2026）](https://arxiv.org/abs/2611.26196)、[RoboHarness-RL（2026）](https://arxiv.org/abs/2611.32016) | 开放 VLM 的 RUA 后训练：教师数据、SFT、在线强化学习 | 表明训练范式本身已有工作；需把创新聚焦于数据表征、机制与效率 |
| [Automatic Waypoint Extraction（CoRL 2023）](https://proceedings.mlr.press/v229/shi23b.html) | 自动提取能近似轨迹的少量路点 | 重要对照：检验代码收益是否只是降采样和缩短预测 horizon |
| [What drives the emergence of symbolic mechanisms in large language models?（NeurIPS 2026）](https://arxiv.org/abs/2611.13270) | 控制数据分布变量，研究抽象规则机制及其因果干预 | 理论与实验设计参考 |

**核心 Gap：** 不仅生成能运行的代码，而是结合有物理约束的轨迹与视频进行规模化程序合成，并在受控数据分布下比较不同动作表征的学习效率、抽象规则泛化和因果机制。本大纲尚未构成完整 novelty review，RAPID 和 Demo2Skill 等最新工作需要逐项排查重叠。

## 3. Problem Formulation 与量化指标

定义：

- $S$：当前场景、初始状态、机器人状态及任务相关约束；
- $G$：目标；
- $O$：对象及对象属性；
- $R$：抽象操作规则（由独立于待比较表征的任务、物体状态和事件标注确定）；
- $T$：重定向后的连续轨迹，含位姿及夹爪状态；
- $P$：可执行程序；
- $Z$：待比较的动作表征，可以是量化轨迹、路点、程序等；
- $Y$：任务相关世界状态变化（接触、抓取、打开、释放等）。

### 3.1 决策多样性

在定义好规则粒度后，使用 Shannon entropy：

$$H(R)=-\sum_r p(r)\log_2 p(r),\quad N_{\mathrm{eff}}=2^{H(R)}$$

$N_{\mathrm{eff}}$ 表示规则分布的有效类别数。可同时测规则数、组合覆盖率及条件熵 $H(R\mid O)$。

例如，1000 条数据均是抓取同一种对象的同一操作规则，并不会因为每条轨迹都不同而自动形成1000种决策。若存在需要不同策略的障碍、接触或方向约束，应在规则粒度中体现。

### 3.2 同一决策下的运动变异与语义混叠

$$H(T_q\mid R,S_q,G),\qquad H(R\mid T_q,S_q)$$

其中 $T_q,S_q$ 为具有固定分辨率的量化表示。第一个指标测决策已知时的剩余运动变化，第二个测仅从轨迹及场景恢复操作规则的不确定性；也可报告不给场景时的结果。

- 高条件运动熵不一定都是冗余，需要用执行验证判定哪些变化会影响成功、接触安全和任务约束。
- 不能直接比较连续轨迹的微分熵和离散文本 token 熵，也不能把各自 token 数简单视为信息量。
- 使用经验离散分布、条件编码模型的 held-out cross-entropy（bits/sample）或固定规则分类器估计；报告分辨率、编码器、样本量及估计不确定性。

### 3.3 任务相关信息密度与率失真

将候选表征的任务相关信息与可比码长联合评估：

$$D_{\mathrm{task}}(Z)=\frac{I(Z;Y\mid S,G)}{\mathbb{E}[L(Z\mid S,G)]}.$$

$L$ 是约定编码方案的比特码长，$Y$ 应是跨执行环境可检验的真实状态效果，而不是从代码直接提取的标签。

更稳健的主实验是任务率失真曲线：在相同执行成功率、碰撞率及状态效果误差水平下，比较轨迹、路点和程序需要的码长；共享 SDK/解码器成本明确说明，必要时计入描述长度。

**重要边界：** 若 $P=f(T)$ 只是轨迹的确定性变换，根据数据处理不等式，它不能凭空增加 $T$ 所有的关于同一个目标的 Shannon 信息。假设是更好的压缩、可提取性与有限模型学习效率，而非信息凭空增加。若代码生成还看到了视频、规则标注或教师规划，必须说明且控制额外监督。

### 3.4 语义对齐与可分性

构造配对测试集：

- 正对：物理运动明显不同，目标及抽象规则相同；
- 硬负对：运动形状相似，但对象或因果状态效果不同；
- 额外对照：几何相似且规则相同、几何不同且规则不同。

几何基线用经坐标、时间及尺度规范化的距离，例如 DTW；语义空间用同等容量的编码器及冻结 probe，报告 AUROC、Recall@K、同/异规则距离比、规则分类准确率以及组合 OOD 表现。验证独立标注，避免规则标签直接泄漏到对比结果。

## 4. 借鉴 Princeton NeurIPS 2026：数据多样性如何诱导抽象规则

论文研究 ABA/ABB 等受控序列任务，通过样本数量、词表大小、规则数、Role-Token Bias 四个变量改变数据分布。固定小词表，将规则数由 2 增加到 10，因果干预的 Flip Rate 从约 5% 升至 95%；在该受控任务中，数据丰富程度比特定 Transformer 结构更能解释符号机制的形成。

论文原本的主要机制指标是对内部激活进行概念交换：

$$z'_{t,\ell}=z_{t,\ell}-\hat e_{A,\ell}+\hat e_{B,\ell}.$$

观察模型输出是否随抽象规则交换而改变，而非只是 probe 能否分类。它没有提出一个适用于所有数据集的统一多样性熵公式。

可迁移的受控实验轴：

| Princeton 论文的实验变量 | 对应机器人实验 |
|---|---|
| 训练样本量 | 100、1000、10000 条 episode（建议规模） |
| 词表大小 | 物体种类、属性及场景数量 |
| 规则数量 | 抓取、放置、推、拉、开合及其组合 |
| Role-Token Bias | 对象、位置、背景与操作规则之间的非必要绑定 |

对绑定偏差可在可行的共享操作集合内定义 $B=I(O;R\mid S_c,G_c)/H(R\mid S_c,G_c)$（分母非零时）；$S_c,G_c$ 仅包含用于分层的可行性约束，而不是唯一确定规则的完整指令。另以预设角色独占样本的比例做直接控制。不要把合理的物理 affordance 误判为捷径。

设计低/高规则覆盖 × 低/高轨迹变化的因子实验，尽量固定 episode 数、训练 token/计算预算以及评估规则。分别测试训练中未出现过的对象—规则组合、场景和本体。

可选的机制研究：从模型内部提取独立标注的操作规则概念向量，在匹配场景上交换该向量，测试生成的动作及实际状态变化是否按预期交换；使用随机方向、等范数干预、无关语义和多层对照。与原论文一样，将反事实行为和因果干预分开报告，不能只以 embedding 聚类宣称涌现了符号机制。

**警惕反例：** 变化丰富的原始轨迹可能帮助模型学习不变量。代码若抽象过度，也可能丢失有用的接触与几何信息。实验必须允许轨迹获胜，寻找适用边界，而不是预设结论。

## 5. 技术路线：Trajectory-Guided Video2Code

### 5.1 数据来源与最小验证

已有可用于探索的 [EgoDex → Piper 重定向数据](https://huggingface.co/datasets/angkul07/piper-retargeted)；数据卡称其中 EgoDex 子集为 1574 段、30 个任务。使用前需实际检查动作坐标系、时间戳、位姿、夹爪通道、相机标定、对应视频以及许可证。不应将数据卡描述等同于已完成实机验证。

Piper 有 [原生 SDK](https://github.com/agilexrobotics/piper_sdk) 和 [pyAgxArm](https://github.com/agilexrobotics/pyAgxArm) 接口，可提供末端/关节控制及夹爪等操作。固定一个版本，先在仿真中验证单位、姿态定义和控制模式。

### 5.2 数据合成 pipeline

1. **Ego → Robot**：利用现成重定向结果；必要时提取末端 SE(3)、机器人关节、夹爪状态，以及对象/接触等视频语义。
2. **Trajectory segmentation**：夹爪开合事件、停顿、速度和曲率变化、对象状态改变等，结合自动路点提取，形成操作段。
3. **Program induction**：在 SDK 约束下，为轨迹拟合候选动作函数；结合对象相对坐标、视频语义、多个同类示范，将常数和冗余动作归纳成参数化控制结构。保持可读且可执行。
4. **Execution verification**：在数字孪生/仿真环境里执行候选程序，校验关键位姿、夹爪与接触事件、状态效果、可达性、碰撞、关节限制；过滤或修复失败候选。
5. **Interactive traces**：记录观测、调用参数、真实返回结果、状态改变及重规划。静态成功示范不能凭空提供真实失败纠错逻辑，需要仿真或真实交互采集。
6. **Post-training**：用合格数据构造 SFT；再通过真实运行结果进行多轮 RL。

拟使用的输入是当前可见图像、指令、SDK 文档和必要状态，而非推理时无法获得的未来轨迹。教师端可以利用完整示范生成训练标签，但未来信息不得作为学生测试输入。

目标样例（伪代码，仅表示拟议接口；不是实际 Piper SDK 签名）：

```python
obj = perceive(target)
move_to(above(obj))
move_to(grasp_pose(obj))
close_gripper()
if not grasp_verified():
    retry_with_new_observation()
move_to(above(destination))
move_to(place_pose(destination))
open_gripper()
```

避免把 `pick()` 之类高层技能直接交给控制器，而不让模型学习关键决策。首先比较低层受限 SDK 和对象相对路点；高层技能可另作消融。真实机器人须由受限控制层执行限位、速度限制、碰撞检查和急停功能，程序不得直接绕过。

### 5.3 推荐数据 schema

```text
episode_id, task_instruction, observation_t, robot_state_t,
reference_retargeted_trajectory, rule_annotation, api_spec_version,
program_target, tool_call, tool_result, observation_t+1,
object_state_delta, success, collision, error_type,
simulation_seed, source_provenance, verification_status
```

## 6. 实验矩阵与评测

| 组别 | 训练目标 | 主要回答的问题 |
|---|---|---|
| A | 连续轨迹 / 传统 VLA 式动作预测 | 原始基线 |
| B | 自动路点 / 参数化短轨迹 | 排除仅因压缩时长获得收益 |
| C | 按帧生成对应 SDK 指令 | 排除代码文本本身的收益 |
| D | 参数化顺序程序 | 测量结构抽象的贡献 |
| E | 可观测反馈 + 条件控制程序 | 测量闭环、纠错能力 |
| F（扩展） | E + CUA 数据混合后训练 | 检验跨领域迁移，而非主线必需 |

方法间尽量共享视觉 backbone、可用输入、数据 split、物理环境和底层安全控制；分别报告固定 episode 数与固定训练 FLOPs/token 预算下的结果。不同输出头、教师额外语义、预训练代码先验以及 SDK 算法能力均为潜在混杂因素，需通过单独消融或条件化对照说明，不强行宣称完全等价。

**评测指标：**

- 表征：规则熵/组合覆盖、条件编码长度、几何—语义配对 AUROC、任务率失真；
- 性能：任务成功率（带置信区间）、物理状态效果、碰撞/约束违反率、执行延迟；
- 学习效率：成功率 versus episode、训练 token 和 FLOPs，训练过程中抽象规则 probe/干预效果；
- 泛化：新对象、新布局、新规则组合、外部扰动和相同接口下的跨本体；
- Agent：工具错误率、重复调用率、恢复成功率、每任务调用次数。

数据拆分按任务组合、场景及人/源视频去重，防止重叠泄漏。报告多个训练种子。不能把同一 episode 的相邻帧当作独立实验样本统计。

## 7. 最小可行科研版本（MVP）

建议先做小规模受控环境，而不是直接投入大规模 VLM 后训练：

- 阶段 A：选取 5–10 种典型规则，构造正对和硬负对，建立独立物理/语义标注；完成分布轴、表征指标与基线测量。
- 阶段 B：使用数百段 EgoDex-Piper 数据跑通轨迹分段 → 程序合成 → 执行验证；记录成功率、验证失败类别、码长与任务保真度。
- 阶段 C：在仿真中控制规则多样性与运动变化，训练小模型，优先比较 A/B/C/D 组，获得样本效率与 OOD 曲线。
- 阶段 D：在结果支持时扩展到开放 VLM、在线 RL、真实 Piper 以及跨本体；最后考察 CUA 混训和机制干预。

**Go/No-Go：** 如果程序表征在充分控制路点、教师监督和控制接口后仍有稳定的 OOD 或样本效率增益，再扩大规模。若收益主要来自底层技能库，应重新将贡献定位为接口/控制系统，而不是更优表征。若关键接触技能损失过大，转向程序化高层决策 + 连续低层轨迹的混合表征。

## 8. 论文定位与可能贡献

暂定英文题目：

**From Trajectories to Programs: Measuring the Learnability of Robotic Action Representations**

三个候选贡献（待实验验证）：

1. 提出一组可操作的多样性、决策冗余、语义混叠与任务率失真诊断指标。
2. 提出以重定向轨迹和 Ego 视频共同约束的程序归纳及执行验证流程，利用已有机器人 SDK 形成可扩展数据产线。
3. 在受控数据分布和后训练消融中研究程序化动作是否加速抽象规则学习、提高有限数据条件下的泛化；揭示收益来源与失效范围。

若只完成数据转换和实机演示，创新性更偏工程；若建立可信的表征指标、受控因子实验、严谨消融和机制证据，可考虑 CoRL/RSS 等机器人会议；具有更广泛学习规律证据时可进一步考虑 NeurIPS/ICLR。录用取决于结果与相关工作的实际差异，不能预先保证。

---

## 9. 参考资料补充

- [The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057)：相关信息与压缩的理论框架。
- [EgoDex-Piper retargeted dataset](https://huggingface.co/datasets/angkul07/piper-retargeted)：待下载检查的候选数据。
- [AgileX Piper SDK](https://github.com/agilexrobotics/piper_sdk)：实际 API 的权威来源。

> 说明：本文为当前讨论生成的研究设计，而非已经进行实验的论文。相关工作的结论来自本次讨论中查阅的公开论文和数据卡；指标组合、程序合成路线、实验矩阵及 MVP 规模是拟议方案。未实际检查数据文件、运行 SDK、训练模型或验证实验结果。


---

# 附录 A：可直接分工实现的实验协议（Implementation Plan v1）

本节明确每个公式的数据来源、计算方法、训练方式、基线和判断标准。优先做 **Exp-0（受控抽象规则）→ Exp-1（已有数据表征诊断）→ Exp-2（闭环策略）**，不必先训练庞大的 VLA。以下数值、阈值和目录是首轮建议，并非实测结果；固定 seed 与配置后，再根据 pilot 调整并冻结最终协议。

## A.1 先把“symbolic”定义成可测量的东西

这里不把“输出代码”本身当作 symbolic intelligence。定义三个由弱到强的判据：

1. **Rule invariance**：同一规则替换物体、颜色、位置、轨迹后，内部表征或可读出的规则保持一致。
2. **Compositional generalization**：能够执行训练中未见过的 object × rule、rule × rule 组合。
3. **Causal rule use**：固定当前查询的视觉输入与指令，只替换内部规则向量，模型因此改变决定及可验证的执行结果，而且变化符合预期规则而不是随机出错。

第 1、2 项是必要的行为或表征证据；第 3 项提供更强的因果证据。程序中存在函数名或条件语句，并不能直接证明模型学会了抽象推理。

## A.2 Exp-0：先复现一个机器人版 ABA/ABB（不需要 EgoDex）

### Step 1：构造一个可以精确控制真值的环境

优先在轻量 2D 状态环境实现，再迁移至 ManiSkill/MuJoCo 等有机械臂的仿真。每个 episode 提供：一个演示（support）、一个新查询（query）、统一的非泄漏指令（例如“根据示范规则完成新场景”）。

规则定义独立于表示，首批选择两个均可执行且输出不同的关系规则：

- R0：把源物体放到与源物体颜色相同的目标区域。
- R1：把源物体放到与源物体颜色不同的目标区域。

每个场景恰好两个目标，保证一个匹配、一个不匹配；目标的左右顺序、坐标、颜色、材质、运动曲率和障碍独立随机化。两条规则均产生有意义且安全可行的完成状态。以后扩展几何关系、相对位置与属性规则，避免不同规则在同一个查询状态中产生相同结果。

例子：

| 条件 | Support | Query | 正确行为 |
|---|---|---|---|
| R0 | 红物体最终进红色区 | 蓝物体，蓝/黄色区 | 选蓝色区 |
| R1 | 红物体最终进绿色区 | 完全相同的蓝物体、蓝/黄色区 | 选黄色区 |

注意：**每对 R0/R1 的 query 必须完全相同**，不把 R0/R1 名称、答案、自然语言规则解释或未来状态当作学生输入。初始 support 尽量匹配（相同布局和物体、仅决策与结果不同）；样本不足以判定规则时增加 support 示例，不纳入不可辨识的样本。

先使用状态向量与同一轻量渲染器；后续为所有组同时加入 RGB、相机标定和机器人状态。所有组共享操作目标、动作库、观测频率、可行性约束和成功函数。

### Step 2：生成同源数据，不要分别为轨迹和代码随机造数据

对每个规则、对象组合、随机布局、执行轨迹变体和随机种子，保存同一份 Ground Truth episode，然后由 converter 分别输出：

- Dense：固定时间间隔的末端增量位姿和夹爪控制；
- Waypoint：预设误差阈值的自动路点和夹爪事件；
- SDK-flat：与 Dense 一一对应的函数调用（无额外语义）；
- Program-opaque：由同一参考运动和事件归纳的参数化程序，使用匿名 API 名（例如 f0、f1），去掉语义命名先验；
- Program-readable：与 opaque 程序逻辑等价、参数完全相同，仅换成有意义的 SDK 名称；
- Program-feedback：只在后续实验加入条件检查、重新观测和恢复；其额外工具反馈也提供给轨迹基线。

特别设置两个程序条件：**隐式规则**（只提供实际演示调用，不直接写 same_color/different_color 条件）和**显式规则**（程序表达明确的关系运算）。显式组是有用工程上限，但不能用它单独得出“抽象规则自发涌现”的结论；若它获得额外语义监督，应标成增强组并提供匹配的轨迹+规则标签对照。

推荐 schema：

```json
{
  "episode_id": "seed000012",
  "support_id": "ctx000012",
  "query_id": "qry000031",
  "split": "ood_object_rule",
  "rule_id": 0,
  "object_id": 7,
  "layout_id": 31,
  "motion_variant": 3,
  "feasible_targets": [0, 1],
  "correct_target": 0,
  "support_observations": "...",
  "query_observation": "...",
  "trajectory": "...",
  "waypoints": "...",
  "sdk_flat": "...",
  "program_opaque": "...",
  "program_readable": "...",
  "world_effect_gt": {"placed_in_target": 0}
}
```

rule_id、correct_target、world_effect_gt 仅用于采样、监督读出和评估，不作为模型的测试输入。每份派生数据都用同一解释器/控制层运行校验；保留 source episode ID，实现逐 episode 配对比较。

### Step 3：设计数据多样性的四轴

| 因子 | 首轮建议水平 | 固定项 |
|---|---|---|
| 唯一训练 episode 数 N | 500 / 2k / 10k / 50k（toy 环境） | 同一评估集、规则集及对象分布 |
| 对象/属性词表 V | 4 / 16 / 64 | 同样的规则及总样本量 |
| 规则覆盖 K | 2 / 4 / 8 | 尽量固定总 episode；另做固定每规则样本量的对照 |
| 角色绑定偏差 b | 0 / 0.5 / 1 | 保持类别平衡及物理可行性 |
| 规则内运动变体 M | 1 / 4 / 16 | 固定规则数与评估集；区分固定总量与新增数据情况 |

实现 b：抽取比例 b 的可用源物体属性 token 作为 role-exclusive token，一半只出现在 R0，一半只出现在 R1；其余 token 可出现在两种规则。训练后将专属 token 与规则的绑定交换，并确保两种关系仍可物理执行。这里 b 是生成数据时的参数（不是测出来的熵）。另用归一化条件互信息记录实际绑定强度。

无需一开始跑全因子网格。顺序：先做 K=2,V=16,b=0 的 sanity check，后分别改变 b、M、N；确认差异后再做 K、V 及交互项。

**关键 2×2 比较：**

| | 运动实现低多样性 | 运动实现高多样性 |
|---|---|---|
| 规则低多样性 | 少量规则 × 少量运动变体 | 少量规则 × 多种运动变体 |
| 规则高多样性 | 多种规则 × 少量运动变体 | 多种规则 × 多种运动变体 |

所有组的 episode 数可固定（例如 10k），但固定总量会改变每种规则的样本数，因此补做固定每规则曝光量并明确计算预算。机制比较使用两组都见过的规则对，同时单列未见组合测试，不能把未训练的规则硬算成同分布错误。

### Step 4：分割与严谨评估

- IID：新生成的场景，规则和对象组合来自训练分布；
- OOD-object：未见对象/颜色/形状，仍有可观察属性；
- OOD-composition：训练中分别见过对象与规则，但从未见过该配对；
- OOD-bias-reversal：role-exclusive 对象的规则绑定反转；
- OOD-motion：不同相机、接近方向、尺度/时间变化；
- OOD-disturbance：执行期间移动目标、抓取失败（Exp-2）；所有模型可相同频率观测和重规划。

训练、验证、测试按场景 seed、规则组合及源视频分组；签名、标准化参数、聚类、量化器、probe、概念向量均只能使用对应训练或校准集拟合。

## A.3 Exp-1：把公式落成可计算的脚本

### 1）语义有效多样性

从人工或仿真状态标注得到独立 rule_id（可另有 primitive/phase 标签），计数得到经验分布。计算 H(R) 与有效类别数。**同一批原始 episode 的 H(R) 对各表征相同，因此不是证明程序优于轨迹的指标；它是数据分布自变量。**

```python
import numpy as np
def entropy(labels):
    _, n = np.unique(labels, return_counts=True)
    p = n / n.sum()
    return float(-(p * np.log2(p)).sum())

H = entropy(rule_ids)
Neff = 2 ** H
```

例如 1000 条轨迹全是一个决策规则，H=0 bit、Neff=1；四种均匀规则的 H=2 bit、Neff=4。这里统计的是抽象规则多样性，不是接触、几何精度或环境多样性。

再报告实际组合覆盖率（观测到的可行 object × rule 组合数 / 仿真中全部可行组合数）。小样本熵有偏；报告 bootstrap CI 和样本量。规则粒度改变会明显改变熵，因此需先冻结 rule ontology，并报告 primitive、组合规则两个层级。

### 2）运动变异：无需高维熵估计就能启动

对 Dense 轨迹统一转换为机器人基座与对象相对两个坐标系、重采样到统一时间长度（首轮 64 点；另保留真实时长），位移、旋转及夹爪分别设置归一化尺度。不能将重采样丢失的速度或接触变化假定为无关信息。

- 位置距离：欧氏距离；
- 姿态距离：SO(3) geodesic，避免欧拉角角度跳变；
- 夹爪距离：开合状态或宽度差；
- 时间对齐：DTW 或固定时间对齐两种方法；
- 在固定规则、物体/约束分层内计算平均/中位 pairwise distance；
- 同时训练条件自回归编码器，得到测试集负对数概率（bit/episode）。

\[
\widehat L_{\rm traj}=-\frac{1}{n}\sum_{i=1}^{n}\log_2 q_\theta(T_{q,i}\mid S_i,G_i,R_i)
\]

这里 q 是离散轨迹的训练集拟合概率模型（例如按固定 mm/角度分箱、共享自回归 Transformer）。这是真实熵的交叉熵上界估计，而非精确真值。对同样量化精度执行检查；重复多个分辨率，例如 2/5/10 mm（仅仿真 pilot 起点，姿态尺度同样扫参）。

### 3）语义可分性：检验“类似轨迹、不同决策”

对每条 anchor 选一个同规则、几何远的 positive 和一个不同规则、几何近的 hard negative；同时留均匀随机配对，避免 hard mining 自己决定结论。按原 episode 分组划分数据。对每种表征分别训练相同容量的序列编码器（或取共享策略 backbone 的固定位置表示），用相同输入/采样、训练预算和 pooling 方式及相同维数的 embedding。第一轮使用 128 维、L2 normalize。另报告 DTW 和 token/AST edit distance（AST 仅作为程序结构诊断）。

核心度量 Rule Retrieval AUROC：用 cosine similarity 预测 pair 是否属于同一规则。

\[
\mathrm{AUROC}=\Pr[s(x,x^+) > s(x,x^-)] + \tfrac12\Pr[s(x,x^+)=s(x,x^-)] .
\]

实现：

```python
from sklearn.metrics import roc_auc_score
# 先生成独立 pair index、pair label；所有表征共用这些 pair。
scores = (emb[pair_i] * emb[pair_j]).sum(axis=1)
auc = roc_auc_score(pair_same_rule, scores)
```

额外输出 hard-triplet accuracy、Recall@1/5、同规则与异规则的相似度分布。AUROC≈0.5 是随机排序；越高说明该 embedding 中的规则较可区分。不能仅凭这一结果断言因果使用，也不能拿 code encoder 的预训练语义对比完全未训练的 trajectory encoder 当作唯一主结果。

### 4）用预测损失量化“可提取的决策信息”

直接估高维互信息困难。优先使用 held-out probe：以独立规则标签 R 为预测目标，比较两个容量相同的概率分类器：

- base probe：只看公共条件 S（不含直接公开答案的目标/指令）；
- rep probe：看 S 与表征 Z。

用测试集真实类别的平均 NLL（base-2）计算：

\[
\widehat{\Delta I}_{\rm probe}=\operatorname{CE}_{\rm base}(R\mid S)-\operatorname{CE}_{\rm rep}(R\mid S,Z).
\]

它是**相同任务下可提取预测信息的经验差值**，并非一般意义上精确互信息或必然严格下界，因为两个 probe 均有拟合误差。对 Z 分别使用轨迹、路点、程序，并报告线性 probe 和等参数非线性 probe 结果，类别均衡，测试不调参。若完整任务指令唯一决定 R，则此量没有辨别力，应使用无显式规则的 support-query 任务。

若 probe 的基线 CE=2 bits、轨迹 CE=1.4 bits、程序 CE=0.5 bits，则可提取信息差分别是 0.6/1.5 bits（仅为演示数字，不是结论）。同时可用任务效果 Y 作为标签，计算同样的预测信息增益，但不要使用从程序函数名直接生成的 Y。

### 5）率失真与信息密度

每个 episode 用相同可见输入，分别由 Dense、Waypoint、Program 重建并执行。对每种格式用冻结的编码器统计 L（在设定精度下的 bit/episode 或相对固定解释器的码长），并同时报告 API/解码器大小、生成 token 和时间；文本压缩不能只算函数名，不算其参数或调用库成本。

对路点阈值、轨迹量化精度、程序参数精度做 sweep，输出 rate vs effect success / physical error / collision 三类曲线。比较**相同成功率、相同误差和相同安全约束下**所需码长，不强求程序复现无任务意义的每个坐标点。程序无法执行、超时或碰撞时算失败，不能只在成功样本上比较（同时报告成功条件下的码长供诊断）。

## A.4 训练：先建立统一学习任务，再比真正的 policy

### Track I：受控机制模型（优先做；小模型从头训练）

所有模型得到同一 query state 与 support 的公共观测，唯一区别是 support action representation（Dense/Waypoint/SDK-flat/Program-opaque/Program-readable）。**输出统一成相同的下一步目标选择（target 0/1），而不是比较不同动作输出头。**

- 小 GPT-style Transformer：建议 4–6 层、hidden 256–384、4–6 heads；内含 state encoder、action representation encoder 与通用 target head。数据量从 500→2k→10k→50k，先 CPU 或单卡 pilot。
- 每种 action 表征用相同维度投影；Dense 使用量化的坐标通道 token 或固定维度投影，代码用同语法 token 集；输出 target logits 的交叉熵作为共同目标。
- 训练从随机初始化开始，固定参数数量（记录 embedding/输出头差异）、优化器、训练步骤、精度、batch 规则、3–5 个 seed；学习率首先 sweep 1e-4、3e-4。对长输入补做等计算量对照；不偷偷截断某组的必要信息。
- 主结果为 held-out accuracy / OOD accuracy 随 N、训练 steps/FLOPs 的曲线，外加机制指标。共同 head 是为了隔离表征学习与动作执行难度，不能用其成绩代替真正臂操作成功率。

### Track II：程序任务执行模型（共享输入 → 不同动作目标）

在 Track I 完成后，所有模型共享同一观测、任务指令、可用反馈和安全控制器。以同一初始 VLM checkpoint（先 3B–7B，资源不足先冻结视觉与大部分语言层）进行 SFT。先在仿真跑通小模型版本，再扩大到 EgoDex。

- Traj-token：把每步连续动作量化或使用相同可训练 codec，输出动作 token，交叉熵；
- Traj-continuous：共享视觉/语言 encoder + 连续 action chunk head，回归或合适的 diffusion/flow（作为原生 VLA 强基线）；
- Waypoint-token：输出路点与夹爪状态，使用同一插值及控制器；
- SDK-flat：逐动作调用，保证与 Traj-token 一对一，不允许隐藏高层技能；
- Program：输出结构化、可执行的受限程序或 AST，语法解析失败记为失败；
- Program-feedback：输出条件、循环与有限重试，经 sandbox 执行，与同等反馈条件的轨迹 policy 对照。

SFT 对 padding、观测和 tool receipt 做 loss mask，只监督模型应预测的动作 token 或 action chunk。程序需要保留与视觉观测有关的运行参数，不能将真实物体坐标从仿真 oracle 偷给其中一组。所有组共享 perception module，或全部不用；如果由工具提供目标坐标，另给每个模型同一份工具反馈。

建议首轮训练预算：小模型 3 个 seeds；SFT 采用相同 episode、AdamW、验证集 early stopping；报告 token、更新次数、FLOPs 并做相同计算预算复验。LoRA 可先用 r=16/32 试跑，固定视觉冻结策略，但这只是起点，不是已调优超参数。

闭环 RL 是后续独立增量实验，不是 Info/Mechanism MVP 的前置条件。对对应控制组保持相同 rollout 次数、最大调用数/物理步数、安全边界、奖励等。示例奖励：

\[
r=1[\text{goal success}]-\lambda_c1[\text{collision}]
-\lambda_e1[\text{runtime error}]-\lambda_t\,\text{normalized cost}.
\]

权重由验证集确定并冻结，主要结果同时报告原始成功率和安全指标，避免奖励形状本身造成虚假增益。

## A.5 如何复现 Princeton 的 symbolic 量化：RSA + Concept Intervention

### Step 1：选择所有模型共有的内部位置

在 support 与 query 之间加入固定的 [ANCHOR] token；它必须真实参与预测（若 anchor 注意不到 support 或后续 query 不读 anchor，先由可视化/patching 验证）。每个模型都保存该 token 的 residual stream。另选共同的 query 末端位置作对照。

训练中的 support 演示仅通过观测与动作隐含规则；不要把 rule_id 直接作为输入。选固定层和 anchor，而不是轨迹最后一个坐标 token 与代码最后一个语法 token 直接比较。

### Step 2：Representational Similarity Analysis（RSA）

在独立校准集采样约 200 个每规则的匹配 context，改变 token、对象和运动，同时匹配 query。提取每层 anchor activation，计算不同样本间 cosine 矩阵。使用 rule identity 的二值矩阵作为目标，与 neuron representation similarity 做 rank correlation；再分层报告 in-rule similarity − out-rule similarity、线性 probe OOD accuracy。

这是表征证据。必须使用 held-out 对象/场景，去掉重复 context；如果只是同一个物体被同一个函数名编码，则未证明规则不变量。

### Step 3：构建概念向量

固定 layer l，从校准集求均值：

\[
\mu_{0,l}=\frac{1}{n_0}\sum_{i:r_i=0}h^{(i)}_{\mathrm{anchor},l},\qquad
\mu_{1,l}=\frac{1}{n_1}\sum_{i:r_i=1}h^{(i)}_{\mathrm{anchor},l}.
\]

\[
v_l=\mu_{1,l}-\mu_{0,l}.
\]

对 R0 的测试 context 加 v_l，对 R1 减 v_l。输出 query 保持完全不变，只改内部激活。务必在推理 forward 的正确层/位置 hook，运行完整前向而非使用已缓存未干预的 KV。原论文同时在各层进行对应规则均值替换；建议先扫单层，之后预注册 validation 下选定的单层和多层干预结果。

伪代码（PyTorch；实际 hook 根据模型输出结构适配）：

```python
# 用独立 calibration set 拟合 mu0 / mu1。
delta = mu1[layer] - mu0[layer]

def intervene(hidden, anchor_index, direction, scale=1.0):
    hidden = hidden.clone()
    hidden[:, anchor_index, :] += direction * scale * delta
    return hidden

# direction=+1: R0→R1；direction=-1: R1→R0
# 注册到 block 的 residual 输出后重新 forward query；
# 若多层，则对每层使用该层独立的 delta。
```

### Step 4：计算 Flip Rate、因果效果与执行一致性

对每个测试 pair 已知正确原始输出 y_r、正确反事实输出 y_alt，且二者不同。主指标选择原始预测正确的样本：

\[
\mathrm{FlipRate}_{r\to r'}=
\frac{\sum_{i=1}^n1[\hat y_i=y_{r_i}]1[\hat y'_i=y_{r_i'}]}
{\sum_{i=1}^n1[\hat y_i=y_{r_i}]}.
\]

另报告未筛选全体样本上的 target-hit rate、原始 accuracy、原本正确的样本数，防止弱模型筛掉大多数样本后得到虚高 flip rate。

同时统计反事实目标相对于原目标的 logit margin 变化、KL（分布变化诊断）、在真实仿真执行中目标区域是否按预期改变（Execution Flip）。Track I 统一输出 target；Track II 对输出程序或轨迹实际执行后的 object state 判定，不按字符串变化判定。

### Step 5：必须有的干预对照

| 干预条件 | 预期及意义 |
|---|---|
| None / sham（不改） | 基线；应保持原规则 |
| Random unit vector × ||v|| | 排除任意扰动造成错误 |
| Same-rule：替换为同规则、不同对象的匹配激活 | 应较少改变规则，测试不变量 |
| Irrelevant concept（如背景色） | 验证一般语义变化不应诱发目标规则翻转 |
| Rule swap +v/-v | 应定向命中另一个正确规则，而不是随机失败 |
| Real support swap | 直接替换完整示范的行为上限，和内部 patch 分开报告 |
| Scale sweep（0、0.5、1、2 倍） | 诊断干预强度；用验证集选定主设置，测试集不得择优 |

双选项任务中随机预测就可能产生近 50% 翻转。因此只看高 flip rate 不够；至少比随机等范数、sham、无关概念、同规则替换显著更高，同时保留非目标任务能力。检查干预是否破坏执行安全。结果以配对测试集 bootstrap（场景/episode 为簇）、训练种子间均值和区间报告。

若程序表示直接含明确规则标签，则高干预效果可能只是学会读取显式符号；比较隐式程序、匿名函数、同等规则标签轨迹组，才能更有说服力地讨论内部 symbolic mechanism。

## A.6 Baseline 最小集合与每个比较的含义

| ID | 表征/模型 | 必须对比的问题 |
|---|---|---|
| B0 | 不看 support / 不看动作，或随机 target | 检查 query 是否能靠统计捷径单独预测规则 |
| B1 | Dense trajectory + same Transformer（统一 target head） | 受控机制主基线 |
| B2 | Waypoint / matched horizon trajectory | 改进是否仅来自缩短序列 |
| B3 | SDK-flat，逐帧动作变成代码文本 | 改进是否仅来自文本格式 |
| B4 | Anonymous structured program | 纯结构、变量和组合优势 |
| B5 | Readable program | B5−B4 测试代码语义命名/预训练先验的贡献 |
| B6 | Trajectory + 与程序一致的规则/物体语义标签（若程序带额外标注） | 排除额外教师信息和显式规则泄漏 |
| B7 | 原生 continuous-action policy（例如 ACT/action chunk 或 diffusion/flow head） | 程序不能只赢一个刻意弱化的 token 轨迹模型 |
| B8 | Trajectory policy with feedback + replanning | 比较闭环程序时排除 feedback 可见性差异 |
| B9 | 共享低层控制的闭环 code policy | 完整方法 |
| Oracle（仅 sanity） | 真实 R/目标索引或已知规则程序 | 数据生成、验证器、可达性的上限；不参与正常公平训练比较 |

第一次只跑 B0–B5 加 Oracle：同一小模型、同一预测 target。只要有足够数据，再跑 B6（如需要）、B7–B9 实际执行。报告逐项差异，不把不同 backbone、强教师、SDK 封装程度带来的收益混成一个结论。

## A.7 Exp-2：将方法迁移到 EgoDex-Piper 并形成训练数据

1. 首批抽 200 条有清楚对象状态的操作 episode（建议按 task 分层，至少抽查 30 条），实际读取 parquet/episode/video，记录原始控制频率、reference frame、旋转方式、夹爪单位、标注覆盖率。
2. 以开合事件（夹爪宽度阈值）、转折点与停顿分段；拟合 line/pose/waypoint 等最小 SDK 表达。对于每个分段，按相同误差预算增删路点，并禁止将夹爪/contact event 跨段合并。
3. 在同组示范中匹配对象中心坐标和 gripper phase；通过多个实例判断哪些参数可变量化。让代码生成器以确定性约束优先、语言模型生成候选补充，不把规则名称作为唯一正确性标签。
4. 只允许 SDK 白名单、类型检查、单位校验、有限循环/超时；在仿真中运行并核验状态变化。失败保留其错误类型，不制造假 tool receipt。T→code 本身可观测的失败率也是研究结果。
5. 使用匹配源 episode 训练轨迹、路点、逐帧 SDK、程序四组监督。未成功转换的数据须报告覆盖率；可做 intersection（所有方法均可执行）主对照与 all-data 系统对照，防止转换过滤仅留下简单任务。
6. 静态 SFT 学会接口后再引入真实模拟器多轮交互，构造恢复数据或在线 RL。初期运行真实机械臂前完成仿真并安装独立速度/关节限位、碰撞约束及急停。

规则标注：先做可复核的对象状态变化及三到五种 primitive 标签（reach/grasp/transport/release/actuate），再扩展到组合规则；使用两人独立盲标及冲突复核，报告一致率/Cohen kappa。原始人类视频、重定向轨迹和机器人模拟观测可能不完全对齐，数据质量关未通过的 episode 单独放入拒绝集。自然数据难以像 toy 一样控制反事实条件，符号因果验证优先在具备完整 Ground Truth 的模拟环境开展。

## A.8 最终输出哪些图、怎样下结论？

1. **数据诊断图**：H(R)、规则覆盖 vs 规则内轨迹距离/条件码长；展示二者可独立变化。
2. **语义混叠图**：相同/不同规则的几何相似度和表征相似度分布，hard-negative AUROC。
3. **样本效率曲线**：横轴训练 episode 数（另画 FLOPs），纵轴 IID/OOD accuracy 与实机或模拟任务成功率。
4. **Symbolic 机制热图**：layer × anchor 的 RSA/probe/干预效果；配套各干预 control 的 FlipRate。
5. **多样性因子消融**：b、K、M 等轴对 OOD 和因果 flip 的影响；比较不同表征形成规则机制所需数据量/训练步数。
6. **任务率失真**：横轴编码 bit（另报告 token/执行时延），纵轴执行状态误差或成功率，报告碰撞率。
7. **执行基线表**：成功率、OOD、恢复率、碰撞、工具错误、调用次数、资源预算。

建议预先定义成功判据：程序表征相对 Dense、Waypoint、SDK-flat 在至少一个预注册的 OOD 指标上有可靠增益，且机制干预相对随机控制有定向效果；在匹配信息、控制器及计算预算后仍成立，才支持“更容易抽象”的命题。具体效应大小阈值在 pilot 后冻结。若只看到 B5 变好，可能是语言先验；若 B2 同样好，可能只是缩短序列；若只有 B9 变好，可能是闭环接口；若 trajectory 在复杂接触操作更好，则报告边界并考虑混合表征。

## A.9 代码结构、交付物和分工（6 人小组可参考）

```text
project/
  configs/                  # 固定数据 seed、规则、量化参数和预算
  data/generate_toy.py      # rule × object × layout × motion × bias
  data/splits.py            # source episode group split / OOD组合
  data/ego_piper_reader.py  # 实际 EgoDex-Piper 读取和质量检查
  representations/
    dense.py               # 轨迹标准化、量化
    waypoint.py            # 路点与夹爪事件保真
    sdk_flat.py            # 无抽象的一对一工具调用
    program.py             # AST / 参数归纳 / 匿名与可读 token
  env/executor.py           # 同一个安全受限仿真控制器及 state reward
  env/verify.py             # 执行、可达性、物理约束、日志
  metrics/
    diversity.py            # H(R)、Neff、coverage、bias、条件码长
    semantic.py             # pair AUROC、retrieval、probe CE
    rate_distortion.py      # bits / success / physical effects
  models/train_common.py    # Exp-0 共同 target head
  models/train_policy.py    # Exp-2 不同监督头的 SFT
  analysis/intervention.py  # activation cache / matched means / patch
  evaluation/eval.py        # IID/OOD、执行与干预，置信区间
  tests/                    # 对齐、泄漏、程序执行、安全限制
  results/                  # 机器可读 CSV/JSONL + 生成图
```

| 分工 | 第一个交付物 | 验收条件 |
|---|---|---|
| 同学 1：数据与仿真 | toy generator + 反事实配对 split | 同一 query 两条规则对应不同可执行目标，Oracle 接近上限 |
| 同学 2：数学指标 | entropy / coverage / DTW / AUROC / CE 脚本 | 用已知分布的 toy 样本做单测，结果可复现 |
| 同学 3：表征转换 | Dense / Waypoint / SDK-flat / Program 统一 schema | 来源 episode 配对，输出执行误差/有效率及转换失败日志 |
| 同学 4：共同训练模型 | B0–B5 + OOD evaluation | 不泄漏 rule 标签、固定 seed、共享目标输出、记录预算 |
| 同学 5：机制解释 | 逐层 activation cache、RSA、probe、干预控制 | 使用独立 calibration set；报告双方向 flip、random/sham |
| 同学 6：Ego 与闭环 | EgoDex-Piper 抽查、SDK sandbox、闭环 baseline | 实际执行校验（先仿真）、真实 tool feedback、约束日志 |

先共同完成小规模 sanity check：固定种子生成 2k 条训练样本、独立 IID/OOD 测试集（建议各 500–1000 episode），一组 seed 快速验证流程；再扩到 3–5 seeds 和 N sweep。不要因为首轮指标不利就更换规则定义，应保留原配置及结果并预注册后续改动。

**最小结论交付：** 一份 reproducible toy dataset、一套统一表征与训练/干预脚本、至少 B0–B5 的配对结果、4 张核心图（多样性、语义可分性、OOD 学习曲线、因果干预）。此时就能判断是否值得投入 Ego 视频大规模转换与开放 VLM 后训练。

> 本附录为具体实现计划，没有执行模型训练或实际数据验证。阈值、模型尺寸、样本量和任务类型均是建议的 pilot 配置；原 Princeton 论文的公式是内部 activation 概念交换与 Flip Rate，并未证明上述机器人任务一定出现同样的机制。
