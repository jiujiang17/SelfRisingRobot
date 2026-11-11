# robo1 getup PPO

这是一个训练完成的 PPO 模型，用于让 MuJoCo 中的双自由度机器人 `robo1` 从倒地姿态自主起身。

## 文件说明

运行本项目需要以下文件：

- `robo1_getup_ppo.zip`——使用 Stable-Baselines3 PPO 训练完成的模型
- `robo1_env.py`——Gymnasium/MuJoCo 环境
- `robo1.xml`——MuJoCo 模型定义
- `assets/`——`robo1.xml` 引用的 STL 网格模型
- `play_robo1_policy.py`——运行训练完成的模型
- `eval_robo1_policy.py`——从不同倒地姿态开始进行评估
- `search_all_getup.py`——搜索每种倒地姿态对应的候选起身轨迹，并输出用于更新 `getup_reference.py` 的 `BEST_SEQ`
- `getup_reference.py`——用于生成示范数据，包含每种倒地姿态对应的舵机目标角度航点序列
- `scripted_getup.py`——在 MuJoCo 查看器中播放并检查 `getup_reference.py` 定义的起身轨迹
- `pretrain_robo1_from_scripted.py`——根据 `getup_reference.py` 中的轨迹生成观测值与示范动作数据对，并对 PPO 策略进行预训练
- `train_robo1.py`——使用 PPO 继续训练
- `export_policy_header.py`——根据训练完成的模型生成 Arduino 使用的 C 语言头文件
- `requirements.txt`——Python 依赖包列表

## 环境配置

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 运行模型

```powershell
python play_robo1_policy.py
```

如需从指定的初始姿态开始运行：

```powershell
python play_robo1_policy.py --pose roll_pos
python play_robo1_policy.py --pose roll_neg
python play_robo1_policy.py --pose pitch_pos
python play_robo1_policy.py --pose pitch_neg
```

## 评估

```powershell
python eval_robo1_policy.py
```

## 训练

使用 `getup_reference.py` 中定义的起身示范数据预训练初始策略。

如需重新搜索起身轨迹，请运行：

```powershell
python search_all_getup.py
```
将输出的 `BEST_SEQ` 或 `REFERENCE_CANDIDATES` 数组更新到
`getup_reference.py` 的 `getup_sequence_for_pose()` 中。


使用示范数据预训练初始策略：

```powershell
python pretrain_robo1_from_scripted.py
```

执行后会生成 `robo1_getup_ppo.zip`。

随后使用 PPO 继续训练：

```powershell
python train_robo1.py --model-in robo1_getup_ppo.zip --timesteps 200000 --n-envs 6 --model-out robo1_getup_ppo
```

如果需要从零开始训练 PPO，请省略 `--model-in`：

```powershell
python train_robo1.py --timesteps 200000 --n-envs 6 --model-out robo1_getup_ppo
```

## 导出至 Arduino

根据训练完成的模型生成 `policy_network.h`：

```powershell
python export_policy_header.py robo1_getup_ppo.zip -o policy_network.h
```

将生成的 `policy_network.h` 放入 Arduino 程序所在目录后使用。

## 注意事项

- `robo1_getup_ppo.zip` 依赖 `robo1.xml` 和 `robo1_env.py` 中的环境定义。
- 如果缺少 `assets/` 中的 STL 文件，MuJoCo 将无法加载模型。
- 请在项目根目录中运行上述命令。
