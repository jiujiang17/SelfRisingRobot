# SelfRisingRobot

这是使用双轴舵机的自主起身机器人“poco”。

机器人通过 MuJoCo 强化学习获得起身动作，并在搭载 M5Atom 的实体机器人上运行。

详细介绍：

https://homemadegarbage.com/rl13

## 目录

- `3Dmodel/`——实体机器人的 3D 打印模型
- `RL/`——MuJoCo 模型、强化学习环境和训练完成的 PPO 模型
- `Arduino/`——用于 M5Atom 的程序以及导出的策略网络

有关各文件夹的详细使用方法，请参阅其中的 README。

## 3D 模型

`3Dmodel/` 中包含用于制作实体机器人的 STL 文件：

- `footP.stl`
- `arm1P.stl`
- `arm2P.stl`
- `armhornP.stl`

## 强化学习

`RL/` 中包含仿真环境和训练完成的模型。

主要内容：

- MuJoCo 模型
- Gymnasium 环境
- 使用 Stable-Baselines3 PPO 训练完成的模型
- 演示与评估脚本

## Arduino

`Arduino/` 中包含用于控制实体机器人的 M5Atom 程序。

主要内容：

- `robo03.ino`
- `policy_network.h`

`policy_network.h` 是由训练完成的策略转换而成的 C 语言头文件，用于在 M5Atom 上执行自主起身动作。
