# PPO-Clip 损失函数与本工程训练流程

这份笔记从已经学过的 actor–critic 框架继续，不要求先掌握 PPO 的完整数学推导。

先记住一句话：

> actor 决定“做什么动作”，critic 判断“当前状态有多好”；PPO-Clip 在训练 actor 时限制策略一次不要改变得太猛。

## 1. 本工程到底训练几个神经网络

本工程使用 Stable-Baselines3 的 `MlpPolicy`。保存模型中的实际结构是两条独立的 MLP 分支：

```text
4 个观察值
├─ Actor：4 → 64 → 64 → 2 个动作均值
│          另有 2 个可训练的 log_std（动作标准差的对数）
└─ Critic：4 → 64 → 64 → 1 个状态价值 V(s)
```

因此，可以把它理解为训练 **两个神经网络**：

1. actor 网络：输出两个舵机动作的概率分布。
2. critic 网络：输出一个数字，估计当前观察之后能获得的折扣总奖励。

它们被 Stable-Baselines3 包装在同一个 `policy` 对象中，并由同一个 PPO 训练过程管理，但 actor 和 critic 的隐藏层参数并不共用。

连续动作不能只输出一个固定答案。actor 的输出实际表示一个高斯分布：

```text
观察 s
  ↓
actor
  ↓
动作均值 μ = [μ1, μ2]，动作标准差 σ = [σ1, σ2]
  ↓
训练时从分布中采样动作 a；确定性评估时使用均值 μ
```

这里没有长期保存一个额外的“旧 actor 神经网络”。收集经验时，PPO 会把当时的动作对数概率 `old_log_prob` 保存进 rollout buffer；更新时用保存的数据代表旧策略。因此不能因为公式里有“新策略”和“旧策略”，就数成三个网络。

## 2. 网络在本工程里接收和输出什么

环境在 `robo1_env.py` 中定义了观察空间和动作空间：

```python
self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
self.observation_space = spaces.Box(
    low=np.array([-math.pi, -math.pi, -1.55, -1.55], dtype=np.float32),
    high=np.array([math.pi, math.pi, 1.55, 1.55], dtype=np.float32),
    dtype=np.float32,
)
```

每个观察是四个数：

```python
return np.array(
    [roll, pitch, self.target[0], self.target[1]],
    dtype=np.float32,
)
```

它们的含义是：

| 位置 | 含义 | 单位 |
|---|---|---|
| `obs[0]` | foot 的世界姿态 roll | 弧度 |
| `obs[1]` | foot 的世界姿态 pitch | 弧度 |
| `obs[2]` | 舵机 1 当前目标角 | 弧度 |
| `obs[3]` | 舵机 2 当前目标角 | 弧度 |

注意：后两个数是控制目标角，不是 MuJoCo 中测得的实际关节角。

actor 输出的一个动作是两个数：

```text
action = [action1, action2]，每项范围最终限制在 [-1, 1]
```

环境把动作解释为“目标角的增量方向和大小”：

```python
action = np.clip(action, -1.0, 1.0)
self.target += action * self.target_delta
self.target = np.clip(self.target, -self.target_limit, self.target_limit)
```

当前工程中 `target_delta = 0.08` 弧度。因此动作 `[1, -0.5]` 会尝试让两个目标角分别改变：

```text
[1 × 0.08, -0.5 × 0.08] = [0.08, -0.04] 弧度
```

critic 接收相同的四个观察值，但只输出一个标量：

```text
V(s) = 从当前观察 s 开始，未来折扣总奖励的估计值
```

critic 不直接控制机器人，它的输出主要用于计算 advantage，帮助判断某次动作是否比预期更好。

## 3. 从 actor–critic 到 PPO-Clip

普通 actor–critic 已经有两个任务：

- actor 增加好动作的概率，降低坏动作的概率；
- critic 学习预测未来回报。

问题是：如果 actor 一次改得太大，刚收集的经验很快就与新策略不匹配，训练容易突然变坏。

PPO-Clip 为 actor 增加一个“变化幅度保护栏”。它先计算同一个动作在新旧策略下的概率比：

```text
r = 新策略选择该动作的概率 / 旧策略选择该动作的概率
```

程序通常通过对数概率计算它：

```text
r = exp(new_log_prob - old_log_prob)
```

概率比的直觉：

| `r` | 含义 |
|---:|---|
| `1.0` | 新旧策略对该动作的偏好相同 |
| `1.2` | 新策略选择该动作的概率约为原来的 1.2 倍 |
| `0.8` | 新策略选择该动作的概率约为原来的 0.8 倍 |

然后需要 advantage `A`：

```text
A > 0：这个动作比 critic 原先预期的更好
A < 0：这个动作比 critic 原先预期的更差
```

## 4. PPO-Clip 的 actor 损失

PPO-Clip 想最大化下面的目标：

```text
L_clip = mean(min(r × A, clip(r, 1-ε, 1+ε) × A))
```

本工程保存的模型使用：

```text
ε = clip_range = 0.2
```

所以裁剪区间是：

```text
[1 - 0.2, 1 + 0.2] = [0.8, 1.2]
```

优化器执行的是“最小化损失”，所以代码内部使用相反数：

```text
policy_loss = -L_clip
```

### 正 advantage 的数字例子

假设：

```text
A = 2
r = 1.5
```

两个候选值是：

```text
r × A                         = 1.5 × 2 = 3.0
clip(r, 0.8, 1.2) × A        = 1.2 × 2 = 2.4
min(3.0, 2.4)                = 2.4
```

这个动作确实好，但当新策略已经把它的概率提升太多时，收益被限制在 `r=1.2` 的位置，避免继续猛烈更新。

### 为什么不能简单认为 r 永远被改成 [0.8, 1.2]

公式裁剪的是参与目标计算的候选值，并不是把神经网络的真实概率永久强行改写。`min` 与 advantage 的正负一起工作：

- 好动作：限制其概率被过度提高；
- 坏动作：限制其概率被过度降低。

它是一个训练目标上的软限制，不是严格保证每次更新后的所有概率比都一定落在区间内。

### Actor 损失的输入与输出

一个 mini-batch 中，actor 损失需要：

| 输入 | 来源 | 作用 |
|---|---|---|
| `observations` | rollout buffer | 重新让当前 actor 计算动作分布 |
| `actions` | rollout buffer | 计算这些旧动作在当前策略下的概率 |
| `old_log_prob` | 收集经验时保存 | 代表更新前策略对动作的概率 |
| `advantages` | 奖励、critic 和 GAE 计算 | 判断动作比预期好还是差 |
| `clip_range=0.2` | PPO 参数 | 限制策略目标变化幅度 |

输出是一个标量 `policy_loss`。它不是动作，而是反向传播时用来修改 actor 参数的训练信号。

## 5. Critic 损失

critic 预测 `V(s)`，训练目标是根据实际奖励计算出来的 return。可以先把 return 理解为“这次经验显示，从这里开始实际能得到多少折扣奖励”。

```text
value_loss = mean((return - V(s))²)
```

Critic 损失的输入与输出：

| 输入 | 来源 |
|---|---|
| `observations` | rollout buffer |
| `returns` | 奖励、终止信息以及 critic 估计共同计算 |

critic 对每个观察输出一个 `V(s)`；所有样本的误差汇总为一个标量 `value_loss`，再通过反向传播更新 critic。

本模型的 `clip_range_vf=None`，所以价值函数损失没有额外进行 value clipping。不要把 actor 的 `clip_range=0.2` 误认为也自动裁剪 critic。

## 6. 熵损失与总损失

熵衡量动作分布的随机程度。较高的熵通常表示探索更多，较低的熵表示动作更确定。

Stable-Baselines3 PPO 的总损失可以概括为：

```text
total_loss
  = policy_loss
  + ent_coef × entropy_loss
  + vf_coef × value_loss
```

当前保存模型的相关参数是：

```text
ent_coef = 0.0
vf_coef  = 0.5
```

因此本工程当前训练中，显式熵奖励的权重为零，总损失主要是：

```text
total_loss = policy_loss + 0.5 × value_loss
```

actor 自身仍然是随机高斯策略，只是没有额外用熵项鼓励它保持更大的随机性。

## 7. Advantage 和 return 从哪里来

它们不是环境直接返回的，也不是第三个神经网络输出的。

环境每一步只返回：

```python
return obs, reward, terminated, truncated, info
```

PPO 收集一段经验后，根据每步奖励、critic 的 `V(s)`、回合是否结束以及以下参数计算 advantage 和 return：

```text
gamma      = 0.99
gae_lambda = 0.95
```

这里使用 GAE（广义优势估计）。现阶段可以先记住数据关系：

```text
reward + 下一状态价值 - 当前状态价值
                  ↓
         沿时间方向加权累积
                  ↓
              advantage

return ≈ advantage + V(s)
```

本工程还使用 `normalize_advantage=True`，即在 mini-batch 中把 advantage 标准化，使训练尺度更稳定。

## 8. 本工程如何一步一步训练

本工程的推荐流程不是直接让 PPO 从完全随机动作开始，而是“示范轨迹预训练 actor，再用 PPO-Clip 继续优化”。

### 第 1 步：准备每种倒地姿态的参考目标序列

`getup_reference.py` 为四种倒地姿态保存舵机目标角航点：

```python
def getup_sequence_for_pose(pose):
    if pose == "roll_pos":
        return np.array(
            [
                [1.524535, 1.483570],
                [1.550000, 0.069879],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )
```

这些是目标角航点，不是神经网络训练样本本身。工程还提供 `search_all_getup.py` 来搜索候选起身轨迹。

### 第 2 步：把参考轨迹变成 observation–action 样本

`pretrain_robo1_from_scripted.py` 逐步播放参考目标，并根据当前目标误差生成动作：

```python
def scripted_action(env, waypoint):
    error = waypoint - env.target
    return np.clip(error / env.target_delta, -1.0, 1.0).astype(np.float32)
```

随后保存当前观察和示范动作：

```python
observations.append(obs.copy())
actions.append(action.copy())

obs, _, terminated, truncated, _ = env.step(action)
```

于是数据集中的每个样本形如：

```text
[roll, pitch, target1, target2] → [action1, action2]
```

这个阶段虽然让环境运行，但丢弃了返回的奖励 `_`，因此它是在生成模仿学习数据，不是在执行 PPO 更新。

### 第 3 步：创建 actor 和 critic

预训练脚本创建一个 Stable-Baselines3 PPO 模型：

```python
model = PPO(
    "MlpPolicy",
    env,
    n_steps=512,
    batch_size=256,
    learning_rate=3e-4,
    gamma=0.99,
    verbose=0,
    device="cpu",
)
```

这一步同时创建 actor 和 critic。此时它们最初都是随机参数。

### 第 4 步：用示范动作预训练 actor

预训练损失是：

```python
dist = model.policy.get_distribution(obs_tensor)
pred = dist.distribution.mean
loss = torch.mean((pred - act_tensor) ** 2)
```

输入是示范观察 `obs_tensor`，actor 输出动作分布的均值 `pred`，再与示范动作 `act_tensor` 计算均方误差：

```text
模仿损失 = mean((actor 动作均值 - 示范动作)²)
```

虽然优化器写的是：

```python
optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
```

但这条损失的计算路径只经过 actor 的动作均值网络。critic 输出没有参与损失，因此 critic 在这个阶段得不到有效梯度；动作的 `log_std` 也不影响均值误差。这个阶段实际训练的是 actor 的均值网络，而不是 PPO-Clip。

脚本循环 5000 个 epoch，评估四种姿态，然后保存：

```python
model.save("robo1_getup_ppo")
```

### 第 5 步：加载预训练模型并创建 6 个并行环境

正式训练命令是：

```powershell
python train_robo1.py --model-in robo1_getup_ppo.zip --timesteps 200000 --n-envs 6 --model-out robo1_getup_ppo
```

代码加载刚才的 actor 和 critic 参数：

```python
env = SubprocVecEnv([make_env() for _ in range(args.n_envs)])
model = PPO.load(args.model_in, env=env, device="cpu")
```

六个环境分别运行，能更快收集不同倒地姿态下的经验。`--model-in` 省略时，则从随机初始化的 actor 和 critic 开始 PPO 训练。

### 第 6 步：actor 与环境交互，收集 rollout

每个环境每轮收集：

```text
n_steps = 512
```

默认六个环境合计得到：

```text
6 × 512 = 3072 个 transition
```

每个 transition 主要包含：

```text
observation、action、reward、episode_start、old_value、old_log_prob
```

环境执行 action 后，MuJoCo 推进 20 个物理步，再计算新观察和奖励。奖励综合正立程度、正立进步、倾斜、关节运动、目标变化、速度和成功姿态等因素。

### 第 7 步：计算 advantage 和 return

收集完 3072 条经验后，PPO 使用：

```text
gamma = 0.99
gae_lambda = 0.95
```

沿每条时间序列反向计算 advantage 和 return。至此，一个训练样本不再只是 observation–action，还带有训练 actor 和 critic 所需的目标。

### 第 8 步：分 mini-batch，多轮执行 PPO-Clip 更新

本工程设置：

```text
batch_size = 256
n_epochs   = 10（Stable-Baselines3 默认值，保存模型中已确认）
```

3072 条经验每轮可分成：

```text
3072 / 256 = 12 个 mini-batch
```

同一批 rollout 数据重复训练 10 个 epoch，因此通常执行：

```text
12 × 10 = 120 次 mini-batch 梯度更新
```

每次更新中：

1. actor 重新计算动作的 `new_log_prob`；
2. 与保存的 `old_log_prob` 计算概率比 `r`；
3. 用 advantage 和 `clip_range=0.2` 得到 `policy_loss`；
4. critic 预测 `V(s)` 并与 return 计算 `value_loss`；
5. 合成总损失，反向传播；
6. 同时更新 actor 和 critic，并将梯度范数限制在 `max_grad_norm=0.5`。

### 第 9 步：重复“收集—计算—更新”，最后保存

真正启动 PPO 的源码只有一行：

```python
model.learn(total_timesteps=args.timesteps)
```

这行内部不断重复：

```text
并行环境收集经验
      ↓
critic 参与计算 advantage / return
      ↓
PPO-Clip actor 损失 + critic 价值损失
      ↓
反向传播更新两个网络
      ↓
用更新后的 actor 再收集新经验
```

训练结束后：

```python
model.save(args.model_out)
```

保存文件中既有 actor，也有 critic 和优化器状态。部署到 Arduino 时，`export_policy_header.py` 只导出执行动作需要的 actor；critic 只服务于训练，不需要部署到机器人。

## 9. 两个训练阶段不要混淆

| 阶段 | 数据来源 | 损失 | 实际训练对象 | 是否 PPO-Clip |
|---|---|---|---|---|
| 示范预训练 | 参考轨迹生成的 observation–action | 动作均值 MSE | actor 均值网络 | 否 |
| 正式强化学习 | actor 与 MuJoCo 交互得到的 rollout | policy loss + 0.5 × value loss | actor 和 critic | 是 |

示范预训练告诉 actor“可以先照这个动作做”；PPO 阶段再根据真实 reward 判断动作效果，并允许策略改进或偏离示范。

## 10. 一张总表：每种量从哪里来、到哪里去

| 名称 | 形状（单个样本） | 来源 | 用途 |
|---|---:|---|---|
| observation | 4 | 环境 `_get_obs()` | actor 和 critic 的输入 |
| action | 2 | actor 的高斯分布 | 环境控制、计算动作概率 |
| reward | 1 | 环境 `step()` | 计算 advantage 和 return |
| old_log_prob | 1 | 收集 rollout 时的 actor | 计算新旧概率比 |
| advantage | 1 | reward、value、GAE | 训练 actor |
| return | 1 | reward、value、GAE | 训练 critic |
| actor mean | 2 | actor 网络 | 定义动作分布中心 |
| actor log_std | 2 | 可训练参数 | 定义动作分布宽度 |
| value | 1 | critic 网络 | 估计未来折扣奖励 |
| policy_loss | 1 | PPO-Clip 公式 | 更新 actor |
| value_loss | 1 | `return` 与 `V(s)` 的 MSE | 更新 critic |
| total_loss | 1 | 各损失加权求和 | 一次反向传播的最终标量 |

## 11. 现阶段最重要的四点

1. 本工程的 PPO 模型里有 actor 和 critic 两条网络分支。
2. PPO-Clip 裁剪的是 actor 的策略目标，当前 `clip_range=0.2`。
3. critic 用 return 学习 `V(s)`；它不输出机器人动作。
4. 工程先用 MSE 模仿参考动作，再用 PPO-Clip 和环境奖励同时训练 actor、critic。

