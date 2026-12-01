# QVPO独立实现技术报告

## 1. 实现范围与来源

本项目在当前目录独立实现环境无关的PyTorch QVPO模块，不含烟叶复烤代码、工业模型或SC-SQVPO扩展，不安装或运行MuJoCo及机器人任务。

- 论文：Ding等，*Diffusion-based Reinforcement Learning via Q-weighted Variational Policy Optimization*，NeurIPS 2024；[arXiv v3](https://arxiv.org/abs/2405.16173v3)。
- 官方仓库：[wadx2019/qvpo](https://github.com/wadx2019/qvpo)。
- 固定提交：[7f9d9b31274014f6c6d409371874e79733bee26e](https://github.com/wadx2019/qvpo/tree/7f9d9b31274014f6c6d409371874e79733bee26e)，2026-09-02。
- 许可证：MIT；根目录保留官方原文，版权为 `Copyright (c) 2024 Irvine`。
- 原始源码保存在 `vendor/qvpo_official`，SHA-256记录见 `official_source_manifest.json`；源码映射及逐项修改见 `provenance.md`。

**版本解释：** 用户确认采用当前官方分支，而非2024论文同期版本。2024年版本使用双Q；所选提交默认使用TQC风格分位数Critic。本文将论文机制与后续官方实现细节分开描述，不把后者冒充论文原始实验结构，也不声称复现论文性能。

## 2. 整体架构与公开接口

核心模块为配置、扩散策略、条件噪声网络、Critic集成、Q权重转换、回放、训练计算图及公开Agent适配器。环境只提供数值状态、连续动作和转移，不被核心导入。

```text
环境状态 → 扩散候选动作 → Critic均值排序 → 行为动作 → 环境
                     ↓                          ↓
               选中动作及Q权重                回放
                     ↓                          ↓
           加入均匀动作熵正则样本       Critic Bellman/分位数更新
                     ↓                          ↓
               加权去噪损失                目标网络软更新
```

`QVPOAgent(state_dim, action_dim, max_action, config, action_low=..., action_high=...)`
支持单状态/批量状态、CPU/CUDA、对称或逐维非对称动作范围。
`select_action(state, evaluate=False, seed=None)`返回环境尺度NumPy动作。
`update(buffer, env_steps=...)`返回有限的Actor/Critic损失、使用的熵系数及更新计数。
`save/load/from_checkpoint`支持训练状态恢复。

外部回放存储环境尺度动作，更新适配器转换为[-1,1]；不重复归一化。`terminated`控制bootstrap，`truncated`仅控制环境重置。奖励、mask均为[B,1]；mask在适配器中包含一次gamma。

## 3. 扩散Actor

默认网络：32维正弦时间编码 → Linear(32,256) → Mish → Linear(256,32)。拼接噪声动作、时间特征、状态，送入三个256宽隐藏层（Mish）与action_dim线性输出层。时间编码和隐藏宽度可配置。

默认20步cosine调度，另保留linear、VP调度。公式和官方实现对应如下：

\[
x_t=\sqrt{\bar\alpha_t}a+\sqrt{1-\bar\alpha_t}\epsilon,\qquad
\epsilon\sim\mathcal N(0,I),\quad \bar\alpha_t=\prod_{j\le t}(1-\beta_j).
\]

这对应论文式(2)、(3)的前向加噪和噪声预测。反向过程由预测噪声恢复x0、裁剪至[-1,1]、计算DDPM后验均值和方差，再按官方noise_ratio添加噪声；t=0不添加反向噪声。初始噪声始终为高斯。动作最后仿射映射至配置边界。

行为候选默认4、目标候选4、评估候选32；按Critic标量值选最大者。官方所谓deterministic只关闭评估反向噪声，仍有随机初始噪声。本实现默认保持随机策略，通过可选seed在相同设备上复现动作，不将其改为确定性均值策略。

## 4. Critic与Bellman目标

默认5个独立网络，每个三个256宽Mish隐藏层、输出25个分位数；以8组按层打包的权重/偏置实现批量矩阵乘。输出形状[B,5,25]。用于动作排序的Q为所有网络/分位数的均值。

对下一状态产生4个目标Actor动作，用目标Critic均值选择最佳候选；将该动作的125个分位数展平排序，删去最高10个，保留115个目标样本：

\[
y_j=r+\gamma(1-\mathrm{terminated})z'_j,\quad j=1,\ldots,115.
\]

不会对每个网络分别排序后再拼接；也不会用普通双Q均方误差替代默认Critic。目标值不包含SAC式熵减项。

\[
\delta_{n,i,j}=y_j-z_{n,i},\quad \tau_i=(i+0.5)/N,\quad
L_Q=\operatorname{mean}_{b,n,i,j}\bigl[|\tau_i-\mathbb1_{\delta<0}|H_1(\delta)\bigr].
\]

H1在绝对误差不超过1时为0.5δ²，否则为|δ|−0.5。该公式源自所选官方 `quantile_huber_loss`，不是论文专门给出的QVPO新公式。保留官方可选double模式，但默认和主要验收均为分位数模式。

## 5. Q加权优化及熵正则

论文式(5)/(6)对应加权噪声预测损失；式(9)对应qadv。每个回放状态由**当前Actor重新生成**64个候选，并非直接对回放动作做加权克隆：

\[
\hat V(s)=\frac1M\sum_m Q(s,a_m),\quad
w(s,a)=\max(Q(s,a)-\hat V(s),0).
\]

默认选Q最高的1个动作；可选top-k，保持状态/动作/权重顺序一致。Q、选中动作和权重detach，不通过Critic或整个采样链反向传播策略梯度。

对误差e=ε−εθ(x_t,t,s)，官方损失为 `mean(w * e.square())`，同时对样本和动作维度取均值。未引入额外权重和归一化。论文式(4)的时间系数按式(5)及官方实现省略。

保留qadv、qcut、qrelu、qexpn、qcut0n、qcut1n。qexpn先使用更新后的运行均值/标准差标准化，再截断到[-8,8]，乘beta并取指数；运行统计系数默认0.001。不是所有转换都使用标准差，不能把这类稳定化机制错误地套在qadv上。

论文4.3节的熵正则以均匀动作去噪训练近似实现。每个选中样本增加10个U([-1,1]^A)动作，相应权重为αw，拼接后统一取均值。因此：

\[
L_\pi=(L_{selected}+10\alpha L_{uniform,w})/11.
\]

这里Luniform,w已包括原选中样本权重，但不含α。该缩放不能随意改成两个均值直接相加。熵正则不是精确的扩散策略微分熵，也不计算不可得的logπ。

α默认0.02，训练入口在更新后设为 `min(alpha0, max(0.002, alpha0*(1-env_steps/total_steps)))`。α=0时不添加熵样本。此行为及其调度顺序沿用官方。

## 6. 更新、回放和检查点

每次更新：采样Critic批次 → 目标Actor采样/目标Critic截断 → Critic反向更新 → 按policy_freq独立采样Actor状态 → 当前Actor候选增强/赋权/熵样本 → Actor更新 → Critic软更新 → 按内部更新计数更新目标Actor。

优化器为Adam，Actor学习率1e-4、Critic 3e-4、eps=1e-5；CUDA使用官方fused Adam；梯度裁剪阈值2，tau=0.005。目标网络更新为 `target ← (1−tau)target + tau online`。目标参数不接收损失梯度。

回放为NumPy环形数组、有放回采样和局部可保存随机数生成器；保存有效数据、容量、写指针及采样RNG。空缓存、非法维度、非有限转移或越界动作在公共接口报错。

Agent检查点包括在线/目标模型、两个优化器、配置和动作边界、统计、步数、熵系数和随机状态。训练器另保存回放、环境状态/RNG、回报累计。跨进程续训需两份文件，而非只有Actor权重。加载仅支持可信文件。跨设备可加载；不保证跨设备逐位数值一致。

## 7. 修改与未采用内容

详细映射见 `provenance.md`。默认FP32/eager为跨平台工程选择；编译和FP16选项保留，但不声称其速度已复现。新增可配置网络宽度、批量API、完整保存/恢复、日志和Toy环境。

仅对退化情况增加保护：候选总数为1时std=0；qexpn运行std分母最小1e-8。正常输入与官方输出对照。保留上游初始化辅助函数的实际行为，包括其返回截断张量未被写回的实现细节。

所选提交本身已删除动作梯度增强与第二回放缓存；本地未添加这些旧分支。未运行官方机器人脚本、未迁入工业代码，未新增阶段嵌入、动作掩码或SC-SQVPO算法。

## 8. 环境和实际验证

独立Conda环境 `qvpo` 位于 `D:\Anaconda\envs\qvpo`。
实际版本：Python 3.10.22、PyTorch 2.5.1+cu121、NumPy 1.26.4、pytest 8.3.5；GPU为NVIDIA GeForce RTX 3060。`pip check`返回No broken requirements found，实际CUDA张量运算成功。MuJoCo、mujoco-py、Gym和Gymnasium均未安装。

原Conda HTTP镜像失效，改用官方HTTPS源；部分包下载中断后重试/续传成功。首次pip调用继承了用户site-packages并移除用户级NumPy副本，随后恢复原版本1.23.5，并为新环境设置PYTHONNOUSERSITE=1。原base NumPy版本核查仍为1.23.5。后续验证全部在隔离环境中执行。

运行命令（在项目根目录）：

环境创建和安装实际采用以下主要命令（下载故障的重试过程见上文）：

```powershell
conda create -n qvpo python=3.10 pip -y --override-channels -c https://repo.anaconda.com/pkgs/main
conda env config vars set -n qvpo PYTHONNOUSERSITE=1
conda run -n qvpo python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
conda run -n qvpo python -m pip install numpy==1.26.4 pytest==8.3.5 --use-deprecated=legacy-resolver
conda run -n qvpo python -m pip install -e ".[dev]" --no-deps --no-build-isolation
```

其余PyTorch依赖也在禁用用户包继承后补齐；全部精确版本以 `requirements-lock.txt` 为准。
`environment.yml`用于重新创建环境，`requirements-lock.txt`用于固定实际pip依赖。

功能验证命令：

```powershell
conda run -n qvpo python -m pip check
conda run -n qvpo python -m pytest -q --junitxml=outputs/pytest.xml
conda run -n qvpo python -m examples.train_toy --device cpu --output outputs/toy_cpu
conda run -n qvpo python -m examples.train_toy --device cuda --output outputs/toy_cuda
conda run -n qvpo python -m examples.inference outputs/toy_cpu/checkpoint.pt --device cpu --seed 123
conda run -n qvpo python -m examples.inference outputs/toy_cuda/checkpoint.pt --device cuda --seed 123
conda run -n qvpo python -m examples.train_toy --device cpu --stop-at 200 --output outputs/resume_cpu
conda run -n qvpo python -m examples.train_toy --device cpu --resume outputs/resume_cpu --output outputs/resume_cpu
conda run -n qvpo python -m examples.verify_artifacts
```

最终单元测试结果：**63 passed，0 failed，0 skipped，4.94秒**。包括移植的官方回归测试，编译路径使用fullgraph/eager后端测试；未验证Windows Inductor性能。

验证层次：

| 层次 | 实际覆盖内容 |
|---|---|
| 官方输出对照 | 三种调度；加噪/后验/反向链；全部Q转换；所有转换下含熵Actor损失及梯度；CPU/CUDA完整默认网络一次更新及四套网络参数精确相等 |
| 独立公式测试 | 加权MSE；手算Huber；选择最佳动作后池化分位数截断/Bellman目标；终止mask；熵样本权重及1/11损失尺度；软更新 |
| 单元功能测试 | batch=1及多batch；动作范围；随机种子；回放覆盖/采样；Actor/Critic更新；延迟更新；检查点及下一次更新完全重现 |
| 集成功能测试 | CPU/CUDA训练400步；保存加载；独立进程推理；CPU跨进程200+200步续训 |
| 未验证 | 真实工业任务、机器人任务、论文回报/样本效率、广泛超参鲁棒性、Inductor性能、跨硬件逐位一致性 |

依赖、设备和测试原始证据见 `outputs/environment.json`、`outputs/pip_check.txt`、`outputs/pip_freeze.txt`、`outputs/conda_explicit.txt`、`outputs/pytest.log`、`outputs/pytest.xml`。

## 9. 最小数值环境结果

状态为二维位置与速度，动作二维且在[-1,1]；动力学 `v'=0.8v+0.2a`、`p'=p+0.1v'`，目标[0.5,-0.5]，奖励为负目标平方距离减0.05动作平方成本。每回合20步时间截断并保留bootstrap。

Toy配置：宽度32、时间维8、4步扩散、8个训练候选、batch16；Critic仍为5×25分位数且保留截断、熵正则、目标网络。40步预热，第40步开始更新。

| 设备 | 交互步/回合/更新 | 最后Critic损失 | 最后Actor损失 | 保存前后动作 |
|---|---|---|---|---|
| CPU | 400 / 20 / 361 | 0.00793069694 | 0.00685882987 | 精确一致 |
| CUDA | 400 / 20 / 361 | 0.00665802881 | 0.01177176461 | 精确一致 |

两次运行Actor/Critic参数均发生变化，全部记录损失有限。零状态、seed123的独立推理：CPU动作[0.0621267781,-0.4050994217]；CUDA动作[0.1593460441,-1.0]。不同设备训练产生不同模型是预期行为。

CPU连续400步与分进程200+200步的完整检查点、训练器状态及逐步指标由 `examples.verify_artifacts` 比较，结果见 `outputs/artifact_verification.json`。这些结果仅证明实现功能与恢复一致性，不是QVPO论文任务性能复现。

产物比较实际返回：`checkpoint.pt_exact=true`、`trainer.pt_exact=true`、`metrics_exact=true`、`cpu_independent_inference_exact=true`、`cuda_independent_inference_exact=true`。

## 10. 自定义环境接入与后续比较

自定义环境只需实现 `reset(seed)->(state,info)` 与 `step(action)->(next_state,reward,terminated,truncated,info)`，提供固定状态/动作维度和有限动作边界。训练器负责收集转移、预热、环境步计数及episode重置；核心无需导入具体环境。

若存在有限时域的真正任务结束，应标记terminated；单纯采集时间上限使用truncated。工业状态的归一化、约束处理和奖励设计由未来环境定义，本项目没有预设五阶段专用结构。

SC-SQVPO后续应独立模块或显式开关实现，并固定本报告提交、配置、环境、随机种子、步数和评估候选数作公平消融。当前完成的是算法实现及功能核验，真实任务适用性与性能仍待后续实验。
