# SelfRisingRobot 小白入门路线

建议按照“先运行、再理解模型、再理解环境、最后训练”的顺序学习。不要一开始就钻进 PPO 数学公式或神经网络内部源码。

## 1. 认识项目目录

项目根目录是：

```text
C:\Users\Administrator\Desktop\ww\SelfRisingRobot
```

不是：

```text
C:\Users\Administrator\Desktop\ww\RL
```

主要目录：

```text
SelfRisingRobot
├── 3Dmodel    实体机器人的 3D 打印模型
├── Arduino    实体机器人控制程序
└── RL         MuJoCo 仿真和强化学习
```

初学阶段先专注：

```text
SelfRisingRobot\RL
```

暂时不用深入研究 `Arduino` 和 `3Dmodel`。

## 2. 避免 Python 环境混乱

如果终端同时出现：

```text
(base)
(budaowong-RL)
panda-gym
.venv
```

说明可能同时激活了多个 Conda 或 venv 环境。

初学阶段建议不依赖终端中的环境名称，而是直接指定项目解释器。

先进入正确目录：

```powershell
cd C:\Users\Administrator\Desktop\ww\SelfRisingRobot\RL
```

检查项目解释器：

```powershell
& .\.venv\Scripts\python.exe -c "import sys; print(sys.executable)"
```

应输出：

```text
C:\Users\Administrator\Desktop\ww\SelfRisingRobot\RL\.venv\Scripts\python.exe
```

以后可以统一这样运行脚本：

```powershell
& .\.venv\Scripts\python.exe .\脚本名.py
```

这样即使终端提示符里还有 `(base)`，也不会误用 Conda 的 Python。

## 3. 第一阶段：先看机器人动起来

先运行人工编写的起身动作：

```powershell
& .\.venv\Scripts\python.exe .\scripted_getup.py --pose roll_pos
```

再分别观察其他倒地姿态：

```powershell
& .\.venv\Scripts\python.exe .\scripted_getup.py --pose roll_neg
& .\.venv\Scripts\python.exe .\scripted_getup.py --pose pitch_pos
& .\.venv\Scripts\python.exe .\scripted_getup.py --pose pitch_neg
```

这一阶段只观察：

- 机器人初始向哪个方向倒下；
- 两个舵机分别带动哪些部件；
- `arm1` 转动时哪些部件跟随；
- `arm2` 转动时哪些部件跟随；
- 起身动作是否成功。

然后播放训练好的 PPO 策略：

```powershell
& .\.venv\Scripts\python.exe .\play_robo1_policy.py --pose roll_pos
```

理解两者区别：

```text
scripted_getup.py       人工规定动作
play_robo1_policy.py    神经网络根据观察决定动作
```

完成标准：能够正常打开 MuJoCo 窗口，并看懂机器人从哪种姿态开始运动。

## 4. 第二阶段：读懂 `robo1.xml`

同时打开：

```text
RL\robo1.xml
RL\MUJOCO_XML_GUIDE_ZH.md
```

重点理解六个概念：

```text
mesh      加载 STL
geom      显示或碰撞形状
body      刚体和坐标系
joint     允许 body 相对父 body 运动
inertial  质量、质心和惯性
actuator  控制关节
```

应该能够独立画出运动学树：

```text
world
└── foot
    ├── ATOM
    ├── servo1
    └── arm1
        └── servo2
            └── arm2
```

需要能回答：

### foot 为什么能整体移动

因为它有：

```xml
<joint type="free"/>
```

### arm1 为什么能转动

因为它有：

```xml
<joint name="servo1_joint" .../>
```

### servo2 为什么跟随 arm1

因为它是 `arm1` 的子 body，而且没有自己的 joint。

### arm2 为什么还能单独转动

因为它有：

```xml
<joint name="servo2_joint" .../>
```

完成标准：能够指出每个 STL 属于哪个 body，以及两个旋转关节分别带动哪些部件。

## 5. 第三阶段：理解人工起身轨迹

先看：

```text
RL\getup_reference.py
```

这个文件保存不同倒地姿态对应的舵机目标角度，例如：

```python
[
    [1.524535, 1.483570],
    [1.550000, 0.069879],
    [0.0, 0.0],
]
```

每一行表示：

```text
[舵机1目标角度, 舵机2目标角度]
```

然后看：

```text
RL\scripted_getup.py
```

阅读时寻找这条数据流：

```text
选择倒地姿态
    ↓
getup_sequence_for_pose()
    ↓
获得一系列舵机目标角度
    ↓
写入 data.ctrl
    ↓
调用 mujoco.mj_step()
    ↓
机器人运动
```

这一阶段帮助理解：不使用强化学习时，如何直接控制 MuJoCo 机器人。

完成标准：能够解释参考序列中一行的两个数字分别控制什么。

## 6. 第四阶段：读强化学习环境

同时打开：

```text
RL\robo1_env.py
RL\ROBO1_ENV_GUIDE_ZH.md
```

推荐阅读顺序：

1. `__init__()`：加载 XML，定义动作和观察；
2. `reset()`：设置随机倒地姿态；
3. `_get_obs()`：策略能够看到什么；
4. `step()` 前半段：动作怎样改变舵机目标；
5. `step()` 奖励部分：什么行为会得到奖励；
6. `goal_pose`：怎样才算成功；
7. `terminated` 和 `truncated`：回合怎样结束。

最重要的数据循环：

```text
obs
  ↓
PPO
  ↓
action
  ↓
改变舵机 target
  ↓
MuJoCo 仿真
  ↓
reward + 新 obs
```

重点理解：

```python
self.target += action * self.target_delta
```

策略输出的不是绝对舵机角度，而是：

> 这一时刻应该让舵机目标角度增加或减少多少。

完成标准：能够用自己的话解释一次 `step(action)` 中发生了什么。

## 7. 第五阶段：理解观察和奖励

当前策略观察：

```text
[roll, pitch, target1, target2]
```

动作：

```text
[action1, action2]
```

奖励主要鼓励：

```text
机器人变直
机器人继续向直立方向进步
最后回到稳定站立姿态
```

同时惩罚：

```text
倾斜
整体速度过大
舵机高速运动
动作过大
目标角度变化过猛
站立后舵机没有归零
```

先用中文解释每一个奖励项，再理解数学表达式。暂时不需要研究 PPO 神经网络内部公式。

完成标准：看到某个奖励项时，能解释它希望机器人表现出什么行为。

## 8. 第六阶段：评估现有策略

运行：

```powershell
& .\.venv\Scripts\python.exe .\eval_robo1_policy.py
```

观察：

- 不同倒地姿态是否都能成功；
- 最终 `upright` 数值；
- 机器人是否稳定；
- 哪种姿态最容易失败。

这一步帮助区分：

```text
机器人看起来动了
```

和：

```text
机器人真正满足环境定义的成功条件
```

## 9. 第七阶段：进行小规模训练

不要覆盖原模型，使用新的输出名称：

```powershell
& .\.venv\Scripts\python.exe .\train_robo1.py `
  --model-in .\robo1_getup_ppo.zip `
  --timesteps 10000 `
  --n-envs 2 `
  --model-out .\my_first_test
```

训练前后都运行评估，比较结果。

每次只修改一个因素，例如：

- 只修改直立奖励；
- 或只修改动作惩罚；
- 或只修改训练步数。

不要同时修改 XML、奖励函数、观察空间和训练参数，否则失败时很难判断原因。

## 10. 最后再学习 PPO 和实体部署

当能够解释以下问题时，再深入 PPO：

```text
XML 怎样建立机器人？
reset() 怎样设置初始状态？
obs 包含什么？
action 控制什么？
reward 鼓励什么？
回合怎样结束？
```

然后再学习：

- PPO 的 actor 和 critic；
- advantage；
- clip objective；
- 神经网络训练；
- `export_policy_header.py`；
- Arduino 如何执行策略。

## 11. 推荐的完整学习顺序

```text
1. 运行 scripted_getup.py
2. 看懂 robo1.xml
3. 看懂 getup_reference.py
4. 看懂 scripted_getup.py
5. 看懂 robo1_env.py
6. 运行 eval_robo1_policy.py
7. 看懂 train_robo1.py
8. 进行小规模训练
9. 学习 PPO 原理
10. 学习 Arduino 部署
```

## 12. 当前最合适的下一步

先完成以下两件事：

1. 使用项目 `.venv` 成功运行 `scripted_getup.py`；
2. 打开 `getup_reference.py`，确认轨迹中每一行的两个数字如何变成两个舵机的目标角度。

这两步完成后，再继续逐段阅读 `scripted_getup.py`。
