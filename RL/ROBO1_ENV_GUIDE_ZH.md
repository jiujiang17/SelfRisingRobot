# `robo1_env.py` 逐段阅读指南

本文按照 `robo1_env.py` 的代码顺序，解释这个 Gymnasium 环境如何加载 MuJoCo 模型、设置倒地姿态、接收动作、运行仿真、计算奖励并判断起身是否成功。

## 1. 文件的整体作用

`robo1_env.py` 不是 PPO 算法，而是 PPO 与 MuJoCo 机器人之间的环境层。

整体流程为：

```text
reset()
  ↓
把机器人设置成一种倒地姿态
  ↓
返回观察 obs
  ↓
PPO 根据 obs 输出 action
  ↓
step(action)
  ↓
调整两个舵机的目标角度
  ↓
MuJoCo 连续仿真 20 个物理步
  ↓
计算奖励、成功条件和结束条件
  ↓
返回新的 obs
```

## 2. 导入模块

```python
import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
```

| 模块 | 用途 |
|---|---|
| `math` | 三角函数和圆周率 |
| `Path` | 处理 XML 文件路径 |
| `gymnasium` | 定义强化学习环境 |
| `mujoco` | 运行物理仿真 |
| `numpy` | 数组和数值计算 |
| `spaces` | 定义动作空间和观察空间 |

## 3. 定义四种倒地姿态

```python
FALLEN_POSES = {
    "roll_pos": (math.pi / 2.0, 0.0),
    "roll_neg": (-math.pi / 2.0, 0.0),
    "pitch_pos": (0.0, math.pi / 2.0),
    "pitch_neg": (0.0, -math.pi / 2.0),
}
DEFAULT_FALLEN_POSES = tuple(FALLEN_POSES.keys())
```

字典中的两个数是：

```text
(roll, pitch)
```

| 名称 | roll | pitch | 含义 |
|---|---:|---:|---|
| `roll_pos` | +90° | 0° | 向一个侧面倒下 |
| `roll_neg` | -90° | 0° | 向另一个侧面倒下 |
| `pitch_pos` | 0° | +90° | 向一个前后方向倒下 |
| `pitch_neg` | 0° | -90° | 向相反方向倒下 |

`DEFAULT_FALLEN_POSES` 最终为：

```python
("roll_pos", "roll_neg", "pitch_pos", "pitch_neg")
```

后面的 `reset()` 会从中随机选择一种。

## 4. roll、pitch 转四元数

```python
def roll_pitch_to_quat(roll, pitch):
    cr = math.cos(roll / 2.0)
    sr = math.sin(roll / 2.0)
    cp = math.cos(pitch / 2.0)
    sp = math.sin(pitch / 2.0)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=np.float64)
```

MuJoCo 的 free joint 使用四元数保存姿态：

```text
[w, x, y, z]
```

但倒地姿态使用更容易理解的 roll、pitch 定义，因此该函数负责：

```text
roll、pitch
    ↓
MuJoCo 四元数 [w, x, y, z]
```

这里没有输入 yaw，所以偏航角默认为零。

## 5. 四元数转 roll、pitch

```python
def quat_to_roll_pitch(q):
    w, x, y, z = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    return roll, pitch
```

这个函数执行相反的转换：

```text
MuJoCo 四元数
    ↓
roll、pitch
```

它用于生成观察值和判断机器人是否直立。

```python
sinp = max(-1.0, min(1.0, sinp))
```

这行把 `sinp` 限制在 `[-1, 1]`，避免浮点误差让 `math.asin()` 超出数学定义域。

## 6. 定义环境类

```python
class Robo1GetupEnv(gym.Env):
    metadata = {"render_modes": []}
```

`Robo1GetupEnv` 继承 `gym.Env`，核心接口是：

```python
reset()
step(action)
```

`render_modes` 为空，表示该环境类本身没有实现 Gymnasium 标准渲染模式。项目通过其他播放程序打开 MuJoCo 查看器。

## 7. 加载 MuJoCo 模型

```python
def __init__(self, xml_path="robo1.xml", fallen_poses=None):
    super().__init__()
    self.model = mujoco.MjModel.from_xml_path(str(Path(xml_path)))
    self.data = mujoco.MjData(self.model)
```

这里创建了两个重要对象：

```text
self.model：从 robo1.xml 编译出的模型结构
self.data：当前仿真状态
```

可以这样区分：

```text
model
├── body、joint、geom 的定义
├── 质量和惯性
├── 时间步长
└── 执行器参数

data
├── qpos：当前位置、姿态和关节角
├── qvel：当前速度
├── ctrl：当前执行器控制量
├── xpos：各 body 的世界位置
└── xmat：各 body 的世界旋转矩阵
```

`xml_path="robo1.xml"` 是相对路径，因此通常要在 `SelfRisingRobot/RL` 目录运行程序。

## 8. 环境参数

```python
self.frame_skip = 20
self.max_steps = 700
self.target_delta = 0.08
self.target_limit = 1.55
self.settle_steps = 200
self.fallen_poses = list(fallen_poses or DEFAULT_FALLEN_POSES)
self.current_pose_name = self.fallen_poses[0]
```

### `frame_skip = 20`

每收到一次强化学习动作，MuJoCo 连续运行 20 个物理步。

XML 中：

```xml
<option timestep="0.001" .../>
```

所以一次强化学习动作持续：

```text
20 × 0.001 = 0.02 秒
```

控制频率为：

```text
1 ÷ 0.02 = 50 Hz
```

### `max_steps = 700`

一个回合最多运行：

```text
700 × 0.02 = 14 秒
```

### `target_delta = 0.08`

一次动作最多使舵机目标角度变化：

```text
0.08 rad ≈ 4.58°
```

### `target_limit = 1.55`

舵机目标角度限制为：

```text
-1.55 ～ +1.55 rad
≈ -88.8° ～ +88.8°
```

### `settle_steps = 200`

设置初始姿态后，先让 MuJoCo 运行：

```text
200 × 0.001 = 0.2 秒
```

使机器人在重力和接触作用下稳定下来。

## 9. 查找 body 和 joint 的数组地址

```python
self.foot_body_id = mujoco.mj_name2id(
    self.model, mujoco.mjtObj.mjOBJ_BODY, "foot"
)
```

XML 使用名称：

```xml
<body name="foot">
```

MuJoCo 内部主要使用整数 ID，所以这里把 `"foot"` 转换成 body ID。

两个关节也先转成 ID，再查找它们在 `qpos` 和 `qvel` 中的地址：

```python
self.servo1_qpos_id = self.model.jnt_qposadr[
    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "servo1_joint")
]
self.servo2_qpos_id = self.model.jnt_qposadr[
    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "servo2_joint")
]
self.servo1_qvel_id = self.model.jnt_dofadr[
    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "servo1_joint")
]
self.servo2_qvel_id = self.model.jnt_dofadr[
    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "servo2_joint")
]
```

`qpos` 和 `qvel` 要分别查找，因为 free joint 中：

```text
qpos 使用 7 个量：位置 3 + 四元数 4
qvel 使用 6 个量：线速度 3 + 角速度 3
```

当前模型的数组布局大致是：

```text
qpos
[0:3]  foot 世界位置
[3:7]  foot 四元数
[7]    servo1_joint 角度
[8]    servo2_joint 角度

qvel
[0:3]  foot 线速度
[3:6]  foot 角速度
[6]    servo1_joint 角速度
[7]    servo2_joint 角速度
```

代码没有直接写死这些下标，而是从模型中查询，更加可靠。

## 10. 计算站立参考高度

```python
self.standing_height = self._compute_standing_height()
```

后面会把机器人当前高度与这个标准高度比较。

## 11. 动作空间

```python
self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
```

策略每次输出两个数：

```python
action = [action1, action2]
```

分别用于改变两个舵机的目标角度，每个数的范围都是 `[-1, 1]`。

动作不是直接角度，也不是直接力矩，而是目标角度的变化方向和幅度：

```text
目标角度变化 = action × 0.08 rad
```

例如：

```python
action = [1.0, -0.5]
```

表示：

```text
舵机1目标角度增加 0.08 rad
舵机2目标角度减少 0.04 rad
```

## 12. 观察空间

```python
self.observation_space = spaces.Box(
    low=np.array([-math.pi, -math.pi, -1.55, -1.55], dtype=np.float32),
    high=np.array([math.pi, math.pi, 1.55, 1.55], dtype=np.float32),
    dtype=np.float32,
)
```

观察值包含四个数：

```text
[roll, pitch, 舵机1目标角度, 舵机2目标角度]
```

注意区分：

```text
target       舵机希望到达的角度
servo_angle 舵机当前实际角度
```

当前观察中包含 `target`，但不包含：

- 舵机实际角度；
- 舵机角速度；
- 根部线速度和角速度；
- foot 高度。

这些量参与奖励计算，却没有全部提供给策略，所以这是一个信息较少、具有部分可观测性的环境。

## 13. 其他初始状态变量

```python
self.step_count = 0
self.target = np.zeros(2, dtype=np.float64)
self.success_count = 0
self.prev_upright = 0.0
```

- `step_count`：当前回合已经执行多少个策略步。
- `target`：两个舵机的目标角度。
- `success_count`：连续满足成功条件的步数。
- `prev_upright`：上一步的直立程度，用于计算进步。

## 14. `_compute_standing_height()`

```python
def _compute_standing_height(self):
    data = mujoco.MjData(self.model)
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[0:3] = [0.0, 0.0, 0.08]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[self.servo1_qpos_id] = 0.0
    data.qpos[self.servo2_qpos_id] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(self.model, data)

    for _ in range(self.settle_steps):
        data.ctrl[:] = 0.0
        mujoco.mj_step(self.model, data)

    return float(data.xpos[self.foot_body_id, 2])
```

该函数创建一个临时 `data`，避免改变训练时使用的 `self.data`。

它设置：

```text
foot 世界位置 = (0, 0, 0.08)
foot 四元数 = (1, 0, 0, 0)，表示不旋转
两个关节角 = 0
两个执行器目标 = 0
全部速度 = 0
```

```python
mujoco.mj_forward(self.model, data)
```

根据当前状态计算 body 世界位置、姿态、geom 位置和动力学中间量，但不推进仿真时间。

随后运行 200 个物理步，让机器人稳定，最后读取：

```python
data.xpos[self.foot_body_id, 2]
```

即 `foot` 在世界坐标系中的 Z 高度，作为正常站立高度。

## 15. `_set_fixed_fallen_pose()`

```python
def _set_fixed_fallen_pose(self, pose_name=None):
    self.data.qpos[:] = 0.0
    self.data.qvel[:] = 0.0

    self.data.qpos[0:3] = [0.0, 0.0, 0.08]
    self.current_pose_name = pose_name or self.current_pose_name
    roll, pitch = FALLEN_POSES[self.current_pose_name]
    self.data.qpos[3:7] = roll_pitch_to_quat(roll, pitch)
    self.data.qpos[self.servo1_qpos_id] = 0.0
    self.data.qpos[self.servo2_qpos_id] = 0.0

    self.target[:] = 0.0
    self.data.ctrl[:] = self.target
    mujoco.mj_forward(self.model, self.data)

    for _ in range(self.settle_steps):
        self.data.ctrl[:] = self.target
        mujoco.mj_step(self.model, self.data)

    self.target[:] = 0.0
    self.data.ctrl[:] = self.target
```

执行过程为：

1. 清空位置和速度；
2. 把 foot 放在 `(0, 0, 0.08)`；
3. 根据名称选择一种倒地姿态；
4. 把 roll、pitch 转成四元数写入 free joint；
5. 两个关节实际角度设为零；
6. 两个舵机目标角度设为零；
7. 调用 `mj_forward()` 更新模型；
8. 仿真 200 步，让倒地姿态稳定。

## 16. `_get_obs()`

```python
def _get_obs(self):
    roll, pitch = quat_to_roll_pitch(self.data.qpos[3:7])
    return np.array(
        [
            roll,
            pitch,
            self.target[0],
            self.target[1],
        ],
        dtype=np.float32,
    )
```

返回给策略的观察为：

```python
obs = [
    机器人整体 roll,
    机器人整体 pitch,
    舵机1目标角度,
    舵机2目标角度,
]
```

roll、pitch 来自 `foot` free joint 的姿态，代表机器人根部相对世界的倾斜。

## 17. `_upright()`：计算直立程度

```python
def _upright(self):
    xmat = self.data.xmat[self.foot_body_id].reshape(3, 3)
    return float(xmat[2, 2])
```

`xmat` 是 foot 相对世界坐标系的旋转矩阵。`xmat[2, 2]` 可以理解为：

> foot 的局部 Z 轴与世界 Z 轴有多么同向。

```text
upright ≈ +1   正立
upright ≈  0   横倒
upright ≈ -1   完全倒置
```

## 18. 读取高度、关节角和关节速度

```python
def _foot_height(self):
    return float(self.data.xpos[self.foot_body_id, 2])
```

返回 foot 的世界 Z 高度。

```python
def _servo_angles(self):
    return np.array(
        [
            self.data.qpos[self.servo1_qpos_id],
            self.data.qpos[self.servo2_qpos_id],
        ],
        dtype=np.float64,
    )
```

返回两个舵机当前的实际角度。

```python
def _servo_velocities(self):
    return np.array(
        [
            self.data.qvel[self.servo1_qvel_id],
            self.data.qvel[self.servo2_qvel_id],
        ],
        dtype=np.float64,
    )
```

返回两个舵机的当前角速度。

需要始终区分：

```text
self.target          目标角度
_servo_angles()      实际角度
_servo_velocities()  实际角速度
```

## 19. `reset()`：开始新回合

```python
def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.step_count = 0
    self.success_count = 0
    pose_name = None
    if options is not None:
        pose_name = options.get("pose")
    if pose_name is None:
        pose_name = self.np_random.choice(self.fallen_poses)
    self._set_fixed_fallen_pose(pose_name)
    self.prev_upright = self._upright()
    return self._get_obs(), {"pose": self.current_pose_name}
```

执行过程：

1. 使用 Gymnasium 的随机种子；
2. 清空步数和连续成功计数；
3. 如果调用者指定倒地姿态，就使用指定姿态；
4. 否则从四种姿态中随机选择；
5. 设置并稳定倒地状态；
6. 记录初始直立程度；
7. 返回观察和姿态名称。

可以指定姿态：

```python
obs, info = env.reset(options={"pose": "roll_pos"})
```

标准返回形式为：

```text
observation, info = env.reset()
```

## 20. `step(action)`：处理动作

```python
def step(self, action):
    action = np.asarray(action, dtype=np.float64)
    action = np.clip(action, -1.0, 1.0)
```

先把动作转成 NumPy 数组，并限制在 `[-1, 1]`。

### 更新目标角度

```python
old_target = self.target.copy()
self.target += action * self.target_delta
self.target = np.clip(self.target, -self.target_limit, self.target_limit)
```

关键是 `+=`：

```text
新目标角度 = 旧目标角度 + action × 0.08
```

策略输出的是目标角度增量，不是绝对目标角度。

### 运行 MuJoCo

```python
for _ in range(self.frame_skip):
    self.data.ctrl[:] = self.target
    mujoco.mj_step(self.model, self.data)
```

将两个目标角度交给 XML 中的 position actuator，并连续运行 20 个物理步，也就是 0.02 秒。

```python
self.step_count += 1
obs = self._get_obs()
```

策略步数加一，并生成新的观察。

## 21. 奖励所需状态

```python
upright = self._upright()
upright_progress = upright - self.prev_upright
self.prev_upright = upright
roll, pitch = float(obs[0]), float(obs[1])
servo_angles = self._servo_angles()
servo_velocities = self._servo_velocities()
foot_height_error = self._foot_height() - self.standing_height
```

- `upright`：当前直立程度。
- `upright_progress`：相比上一步进步了多少。
- `roll`、`pitch`：当前整体倾角。
- `servo_angles`：实际舵机角度。
- `servo_velocities`：实际舵机角速度。
- `foot_height_error`：当前 foot 高度与标准站立高度之差。

## 22. 奖励中的各种惩罚

### 倾斜惩罚

```python
tilt_cost = 0.2 * (roll * roll + pitch * pitch)
```

倾斜越严重，惩罚越大。使用平方可以同时处理正负角度。

### 站立约束开关

```python
stand_gate = float(np.clip((upright - 0.65) / 0.35, 0.0, 1.0))
```

它大致表示：

```text
upright ≤ 0.65   stand_gate = 0
upright = 0.825  stand_gate ≈ 0.5
upright ≥ 1.0    stand_gate = 1
```

机器人还横倒时，不要求舵机归零和高度准确；接近直立后，才逐渐启用这些要求。

### 舵机归零惩罚

```python
servo_zero_cost = stand_gate * 0.5 * float(np.sum(servo_angles * servo_angles))
```

接近站立时，惩罚实际舵机角度偏离零位。

### 目标角度归零惩罚

```python
target_zero_cost = stand_gate * 0.2 * float(np.sum(self.target * self.target))
```

接近站立时，惩罚目标角度偏离零位。

### 高度误差惩罚

```python
height_cost = stand_gate * 5.0 * foot_height_error * foot_height_error
```

接近站立时，要求 foot 高度接近标准站立高度。

### 机器人整体速度惩罚

```python
body_velocity_cost = 0.01 * float(np.sum(self.data.qvel[0:6] * self.data.qvel[0:6]))
```

`qvel[0:6]` 是 free joint 的三维线速度和三维角速度。该项抑制机器人整体移动或旋转过快。

### 舵机速度惩罚

```python
servo_velocity_cost = 0.005 * float(np.sum(servo_velocities * servo_velocities))
```

抑制舵机高速转动。

### 动作幅度惩罚

```python
action_cost = 0.005 * float(np.sum(action * action))
```

抑制过大的策略输出。

### 目标变化惩罚

```python
servo_motion_cost = 0.02 * float(np.sum((self.target - old_target) ** 2))
```

抑制舵机目标角度变化过猛。

## 23. 总奖励

```python
reward = (
    2.0 * upright
    + 8.0 * upright_progress
    - tilt_cost
    - servo_zero_cost
    - target_zero_cost
    - height_cost
    - body_velocity_cost
    - servo_velocity_cost
    - action_cost
    - servo_motion_cost
)
```

正奖励是：

```text
2 × upright           奖励当前已经站得多直
8 × upright_progress  奖励这一动作让机器人变得更直立
```

负奖励要求机器人：

- 不要倾斜太多；
- 站稳后舵机回到零位；
- 站稳后保持正确高度；
- 不要剧烈移动；
- 不要让舵机高速运动；
- 不要输出过大、变化过猛的动作。

## 24. 成功条件

```python
goal_pose = (
    upright > 0.95
    and abs(roll) < 0.25
    and abs(pitch) < 0.25
    and np.max(np.abs(servo_angles)) < 0.12
    and abs(foot_height_error) < 0.02
    and np.linalg.norm(self.data.qvel[0:6]) < 0.25
)
```

必须同时满足：

| 条件 | 含义 |
|---|---|
| `upright > 0.95` | 整体几乎竖直 |
| `abs(roll) < 0.25` | 横滚角较小 |
| `abs(pitch) < 0.25` | 俯仰角较小 |
| 舵机角度 `< 0.12` | 两个舵机接近零位 |
| 高度误差 `< 0.02` | foot 接近标准高度 |
| 根部速度范数 `< 0.25` | 机器人基本稳定 |

满足成功姿态时：

```python
if goal_pose:
    self.success_count += 1
    reward += 5.0
else:
    self.success_count = 0
```

每满足一步就额外奖励 5，并增加连续成功计数。如果中间有一步不满足，计数清零。

## 25. 回合结束条件

```python
terminated = self.success_count >= 50
truncated = self.step_count >= self.max_steps
```

### `terminated`

连续成功 50 个策略步：

```text
50 × 0.02 = 1 秒
```

也就是机器人要稳定保持成功姿态约 1 秒，才算真正起身成功。

### `truncated`

达到 700 个策略步：

```text
700 × 0.02 = 14 秒
```

仍未成功，就因超时结束。

```text
terminated：任务目标达成
truncated：达到最大时间限制
```

## 26. `info` 诊断信息

```python
info = {
    "pose": self.current_pose_name,
    "upright": upright,
    "foot_height_error": foot_height_error,
    "servo_angles": servo_angles.copy(),
    "goal_pose": goal_pose,
    "target": self.target.copy(),
    "success_count": self.success_count,
}
```

这些信息不直接进入策略观察，主要供评估、打印和调试使用：

| 字段 | 含义 |
|---|---|
| `pose` | 当前回合的初始倒地类型 |
| `upright` | 当前直立程度 |
| `foot_height_error` | foot 高度误差 |
| `servo_angles` | 两个舵机实际角度 |
| `goal_pose` | 当前是否满足成功姿态 |
| `target` | 两个舵机目标角度 |
| `success_count` | 连续成功步数 |

## 27. `step()` 返回值

```python
return obs, reward, terminated, truncated, info
```

这是 Gymnasium 的标准格式：

```text
obs         下一时刻的观察
reward      当前动作得到的奖励
terminated  是否因任务成功而结束
truncated   是否因时间限制而结束
info        额外诊断信息
```

## 28. 环境的数据流总结

```text
观察 obs
[roll, pitch, target1, target2]
        ↓
PPO 策略
        ↓
动作 action
[舵机1目标增量, 舵机2目标增量]
        ↓
target += action × 0.08
        ↓
写入 data.ctrl
        ↓
MuJoCo 运行 20 步
        ↓
读取姿态、高度、关节角和速度
        ↓
计算 reward、goal_pose 和结束条件
```

## 29. 阅读时需要特别注意的设计

### 动作控制的是目标角度增量

策略不是直接控制力矩，也不是直接给出绝对角度：

```text
action → 修改 target → position actuator 产生力矩
```

### 观察量比较少

奖励函数使用了实际舵机角度、速度和高度，但策略观察不到这些量，因此学习问题具有一定的部分可观测性。

### 成功不是“瞬间站起来”

机器人必须连续稳定约 1 秒，才能结束回合并判定成功。

### 一次 `step()` 不等于一个物理步

```text
一个环境 step = 20 个 MuJoCo step = 0.02 秒
```

## 30. 一句话总结

```text
策略观察机器人的 roll、pitch 和两个舵机目标角度，
每次输出两个目标角度增量，
环境让 MuJoCo 运行 0.02 秒，
再根据直立程度、进步、稳定性和动作大小计算奖励，
连续稳定站立 1 秒即成功。
```
