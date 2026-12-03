# 对 robo1_env 代码的理解

1. Gymnasium 规定或识别的命名。
2. 当前模型的 `qpos`、`qvel` 布局与 `xpos`、`xmat` 的含义。
3. 查 body 编号、关节编号和数据地址，读取 `qpos/qvel`。
4. `mujoco.mj_forward()` 与 `mujoco.mj_step()` 的区别。

## 1. Gymnasium 规定或识别的命名

- 固定命名：`action_space`、`observation_space`、`reset()`、`step()`。
- 识别命名：`metadata`、`np_random`。
- `reset()` 返回 `(observation, info)`；`step()` 返回 `(observation, reward, terminated, truncated, info)`。
- 其余属性和辅助方法由作者自定义。

## 2. 当前模型的 qpos、qvel 布局与 xpos、xmat 的含义

评级：待填写

按当前 [robo1.xml](../RL/robo1.xml) 的关节结构：先是 foot 的自由关节，再是两个 hinge 关节。

自由关节需要 7 个位置、姿态数值，但只有 6 个速度分量：

| 关节类型 | 占用 qpos | 占用 qvel |
|---|---:|---:|
| free（自由关节） | 7：位置 3 个＋四元数 4 个 | 6：平移速度 3 个＋角速度 3 个 |
| hinge（转动关节） | 1：关节角 | 1：关节角速度 |

因此当前模型中的布局为：

| 数组位置 | 内容 | 单位 |
|---|---|---|
| `data.qpos[0:3]` | 根部自由关节的世界位置 | 米 |
| `data.qpos[3:7]` | 根部自由关节的姿态四元数 `[w,x,y,z]` | 无量纲 |
| `data.qpos[7]` | servo1 实际关节角 | 弧度 |
| `data.qpos[8]` | servo2 实际关节角 | 弧度 |
| `data.qvel[0:3]` | 根部自由关节的平移速度 | 米/秒 |
| `data.qvel[3:6]` | 根部自由关节的角速度分量 | 弧度/秒 |
| `data.qvel[6]` | servo1 实际关节角速度 | 弧度/秒 |
| `data.qvel[7]` | servo2 实际关节角速度 | 弧度/秒 |

`data.xpos[body_id]`：该 body 原点当前的世界坐标 `[x, y, z]`，单位为米。

`data.xmat[body_id]`：该 body 局部坐标系相对世界坐标系的旋转矩阵，以 9 个数保存，可用 `.reshape(3, 3)` 变为 `3×3` 矩阵；它只描述方向，不包含位移。

### 旋转矩阵的理解

设：

```text
a = P b
```

`b` 是物体局部坐标系中的向量，`a` 是旋转后在世界坐标系中的向量，`P` 是旋转矩阵：

```text
P = [r11 r12 r13
     r21 r22 r23
     r31 r32 r33]
```

第一行表示局部三个轴在世界 X 方向上的投影，第二、三行分别表示在世界 Y、Z 方向上的投影。因此，`P` 的每一行与 `b` 做点积，就把 `b` 在三个局部轴上的分量合成为对应的世界坐标分量。旋转矩阵只改变方向，位移由 `xpos` 表示。

## 3. 查编号和地址，读取 qpos、qvel

以本模型的 foot 自由关节为例：

```python
body_id = mujoco.mj_name2id(
    self.model, mujoco.mjtObj.mjOBJ_BODY, "foot"
)                                                    # 名称 → body 编号
joint_id = self.model.body_jntadr[body_id]             # body → 第一个自身关节编号
qpos_adr = self.model.jnt_qposadr[joint_id]             # 关节 → qpos 起始下标
qvel_adr = self.model.jnt_dofadr[joint_id]              # 关节 → qvel 起始下标

pose = self.data.qpos[qpos_adr : qpos_adr + 7]          # free：位置3个＋四元数4个
velocity = self.data.qvel[qvel_adr : qvel_adr + 6]      # free：平移速度3个＋角速度3个
```

只有 `mj_name2id()` 是函数，另外三个是地址数组。上述 body 必须自身有关节；hinge 关节只读取 `qpos[qpos_adr]` 和 `qvel[qvel_adr]` 各一个数。

## 4. mj_forward 与 mj_step

`mj_forward()` 会根据当前的：

```text
data.qpos
data.qvel
data.ctrl
```

更新许多派生结果，例如：

```text
data.xpos       body 的世界位置
data.xquat      body 的世界姿态
data.geom_xpos  geom 的世界位置
data.contact    碰撞接触信息
data.sensordata 部分传感器数据
data.qacc       加速度
```

```text
mj_step ≈ mj_forward 的计算 + 状态积分推进
```
