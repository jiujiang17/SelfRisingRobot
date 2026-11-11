# SelfRisingRobot 学习进度

更新时间：2026-11-06

## 学习方式

- 初学者，中文逐段陪读，从实际源码和数字例子出发。
- 每讲一小段代码，问一个相应问题；等待回答并确认理解后再继续。
- 不理解时拆小概念重讲。用户明确要求跳过时可以跳过。
- 笔记采用“源码截取＋解释”，避免一次铺开整个文件。

## 当前阅读位置

- 路线：`BEGINNER_GUIDE_ZH.md` 第 6 节，阅读强化学习环境。
- 源码：`RL/robo1_env.py`。
- 主线：从 `__init__()` 调用 `self._compute_standing_height()`，跳转阅读该函数。
- 当前停留：用户指定从 `_set_fixed_fallen_pose(self, pose_name=None)` 开始，先讲函数用途、参数与清零操作。
- 最近讨论：该值是 foot body 原点的世界 Z 坐标，不是最低点或质心高度；body 坐标系随刚体平移、旋转，世界坐标系固定。
- 新增专题：从已学的 actor–critic 框架进入 PPO-Clip，已创建 `RL/PPO_CLIP_GUIDE_ZH.md`，下一步可从“两个网络的输入输出”开始逐段确认理解。

## 已讲过的内容

- XML 的 body、joint、geom、mesh、inertial、actuator 以及父子关系。
- `getup_reference.py` 的角度序列和 `scripted_getup.py` 的插值播放。
- `model` 与 `data`、环境控制参数、倒地姿态列表。
- 查找 body/joint ID、qpos 地址与 qvel 地址。
- 四元数、初始化姿态、实际角度和控制目标。
- `mj_forward()`、`mj_step()`、仿真步长与稳定过程。
- `data.xpos` 的行列索引、返回值和站立参考高度。
- PPO-Clip 使用新旧策略概率比、advantage 和 `clip_range=0.2` 限制 actor 更新。
- 本工程的实际网络为 actor `4→64→64→2` 与 critic `4→64→64→1`；示范预训练与正式 PPO 训练是两个不同阶段。

这些内容曾讲解过，并不表示已经全部掌握。

## 有回答证据的理解

- 在“机器人从倒地到站立主要改变 model 还是 data”的问题中，用户回答 `data`。
- 理解 `shape=(2,)` 表示每次动作有两个数字，而非执行两次动作。
- 经过空调设定温度类比，用户正确回答：目标 0.8、实际 0.2 时，`self.target[0]` 为 0.8。

## 需要继续确认

- 用户曾对 `0.3 + (-1) × 0.08` 回答“不知道”，已重新演示为 0.22，但尚无独立回答确认。
- 世界坐标与 body 局部坐标的区别，特别是原点随刚体运动但相对自身恒为零。
- `xpos[foot_id,2]` 返回 body 原点高度，不是几何最低点。
- `[1,0,0,0]` 表示无旋转的姿态状态，不能把四元数后三项理解为普通方向箭头。
- PPO 专题尚待逐段确认：actor 损失的输入输出、critic 的 return 目标、概率比裁剪，以及示范预训练为何不等于 PPO。

## 下次开始方式

当前按用户选择阅读 `_set_fixed_fallen_pose()`。讲完开头后确认 `qvel[:] = 0.0` 是清空速度还是设置目标角度，再继续位置设置和姿态选择。`_get_obs()` 已介绍，但收集观察与执行动作的区别尚未收到回答确认。

## 已有学习资料

- `BEGINNER_GUIDE_ZH.md`
- `RL/MUJOCO_XML_GUIDE_ZH.md`
- `RL/ROBO1_ENV_GUIDE_ZH.md`
- `RL/PPO_CLIP_GUIDE_ZH.md`

读源码时核对当前文件，资料和旧聊天可能落后于代码修改。
