"""机器人起身环境：重置倒地姿态、执行舵机动作、计算奖励和结束条件。"""

import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


FALLEN_POSES = {
    "roll_pos": (math.pi / 2.0, 0.0),#向一侧倒下
    "roll_neg": (-math.pi / 2.0, 0.0),#向另一侧倒下
    "pitch_pos": (0.0, math.pi / 2.0),#向前/后倒下
    "pitch_neg": (0.0, -math.pi / 2.0),#向后/前倒下
}
DEFAULT_FALLEN_POSES = tuple(FALLEN_POSES.keys())
#得到("roll_pos", "roll_neg", "pitch_pos", "pitch_neg")


def roll_pitch_to_quat(roll, pitch):
    """将 roll、pitch（弧度）转换为 [w, x, y, z] 四元数，yaw 为零。"""
    cr = math.cos(roll / 2.0)
    sr = math.sin(roll / 2.0)
    cp = math.cos(pitch / 2.0)
    sp = math.sin(pitch / 2.0)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=np.float64)


def quat_to_roll_pitch(q):
    """从单位四元数 [w, x, y, z] 提取 (roll, pitch)，单位为弧度。"""
    w, x, y, z = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    return roll, pitch


class Robo1GetupEnv(gym.Env):
    """双关节机器人起身环境。

    观察为 [roll, pitch, target1, target2]；动作控制两个目标角度的增量。
    """
    metadata = {"render_modes": []}

    def __init__(self, xml_path="robo1.xml", fallen_poses=None):
        """加载 XML，初始化仿真数据、控制参数和动作/观察空间。

        xml_path 相对当前工作目录；fallen_poses 为可选姿态名称序列，
        None 或空序列使用全部默认姿态。
        """
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(Path(xml_path)))
        self.data = mujoco.MjData(self.model)

        self.frame_skip = 20#一个动作执行20个物理步
        self.max_steps = 700#一个回合最大步数
        self.target_delta = 0.08#控制目标每次最多改变 0.08 弧度self.target += action * self.target_delta
        self.target_limit = 1.55#目标角度不能无限累加
        self.settle_steps = 200#开始前先让机器人稳定一下
        self.fallen_poses = list(fallen_poses or DEFAULT_FALLEN_POSES)#倒下的角度
        self.current_pose_name = self.fallen_poses[0]

        self.foot_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "foot"
        )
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
        #之后可以这样读取：
        #angle1 = self.data.qpos[self.servo1_qpos_id]
        #angle2 = self.data.qpos[self.servo2_qpos_id]
        #angle1_vel1 = self.data.qvel[self.servo1_qvel_id]
        #angle2_vel1 = self.data.qvel[self.servo2_qvel_id]
        self.standing_height = self._compute_standing_height()

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array(
                [-math.pi, -math.pi, -1.55, -1.55],
                dtype=np.float32,
            ),
            high=np.array(
                [math.pi, math.pi, 1.55, 1.55],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )#

        self.step_count = 0
        self.target = np.zeros(2, dtype=np.float64)
        self.success_count = 0
        self.prev_upright = 0.0

    def _compute_standing_height(self):
        """用临时 data 仿真 settle_steps 步，估计站立参考高度。

        返回 foot 原点的世界 Z 坐标（米），不是最低点高度；不修改 self.data。
        """
        data = mujoco.MjData(self.model)
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        data.qpos[0:3] = [0.0, 0.0, 0.08]#要有一个自然落地的动作
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]#表状态，意思是直接把 foot 的姿态设置为与世界坐标轴对齐。
        data.qpos[self.servo1_qpos_id] = 0.0
        data.qpos[self.servo2_qpos_id] = 0.0
        data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, data)#计算前向动力学，更新所有几何体的位置和方向。但是在这里没必要加这一行代码，因为也没有立马要读取信息。

        for _ in range(self.settle_steps):
            data.ctrl[:] = 0.0
            mujoco.mj_step(self.model, data)#推进一个时间步，更新所有几何体的位置和方向。<option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>

        return float(data.xpos[self.foot_body_id, 2])#返回的是foot_body原点在世界坐标的z坐标

    def _set_fixed_fallen_pose(self, pose_name=None):
        """设置倒地状态，将舵机目标归零，再仿真 settle_steps 步。

        pose_name 为预设姿态名称；None 或空字符串沿用当前名称。无返回值。
        """
        self.data.qpos[:] = 0.0#self.data.qpos[:]是按顺序保存每个关节的信息，按照 XML 中关节在 body 树里的顺序，坐标是该body的原点
        self.data.qvel[:] = 0.0

        self.data.qpos[0:3] = [0.0, 0.0, 0.08]
        self.current_pose_name = pose_name or self.current_pose_name#self.current_pose_name是倒下的角度的名称self.fallen_poses里的第一个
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

    def _get_obs(self):
        """返回 float32 观察 [roll, pitch, target1, target2]，单位为弧度。

        前两项是 foot 的世界姿态角，后两项是目标角度，不是实际关节角。
        """
        roll, pitch = quat_to_roll_pitch(self.data.qpos[3:7])#机器人foot
        return np.array(
            [
                roll,
                pitch,
                self.target[0],
                self.target[1],
            ],
            dtype=np.float32,
        )

    def _upright(self):
        """返回 foot 局部 Z 轴与世界 Z 轴夹角的余弦：1 正立、0 横倒、-1 倒置。"""
        xmat = self.data.xmat[self.foot_body_id].reshape(3, 3)#data.xmat，旋转矩阵
        return float(xmat[2, 2])#foot 局部 Z 轴与世界向上的 Z 轴之间夹角的余弦值

    def _foot_height(self):#data.xpos，世界位置坐标
        """返回 foot 原点的世界 Z 坐标（米），不是最低点或质心高度。"""
        return float(self.data.xpos[self.foot_body_id, 2])#foot 原点现在有多高

    def _servo_angles(self):
        """返回两个关节的实际角度数组 [servo1, servo2]，单位为弧度。"""
        return np.array(
            [
                self.data.qpos[self.servo1_qpos_id],
                self.data.qpos[self.servo2_qpos_id],
            ],
            dtype=np.float64,
        )

    def _servo_velocities(self):
        """返回两个关节的实际角速度数组 [servo1, servo2]，单位为弧度/秒。"""
        return np.array(
            [
                self.data.qvel[self.servo1_qvel_id],
                self.data.qvel[self.servo2_qvel_id],
            ],
            dtype=np.float64,
        )

    def reset(self, seed=None, options=None):
        """开始新回合，重置计数和倒地状态，返回 (obs, info)。

        seed 控制随机种子；options={"pose": "roll_pos"} 可指定姿态，
        未指定则随机选择。info["pose"] 记录选中的姿态名称。
        """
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

    def step(self, action):
        """用二维 action 累加舵机目标，仿真 frame_skip 步并计算奖励。

        action 裁剪到 [-1, 1]，乘 target_delta 后累加，目标受 target_limit 限制。
        返回 (obs, reward, terminated, truncated, info)：连续达标 50 步
        时 terminated 为真，达到 max_steps 时 truncated 为真。
        """
        action = np.asarray(action, dtype=np.float64)
        action = np.clip(action, -1.0, 1.0)

        old_target = self.target.copy()
        self.target += action * self.target_delta
        self.target = np.clip(self.target, -self.target_limit, self.target_limit)

        for _ in range(self.frame_skip):
            self.data.ctrl[:] = self.target
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        obs = self._get_obs()#得到foot的roll,pitch,target[0],target[1]，

        upright = self._upright()#获得z轴方向与世界z轴方向的夹角的余弦值
        upright_progress = upright - self.prev_upright
        self.prev_upright = upright
        roll, pitch = float(obs[0]), float(obs[1])
        servo_angles = self._servo_angles()
        servo_velocities = self._servo_velocities()
        foot_height_error = self._foot_height() - self.standing_height#当前高度与参考高度（初始高度）的误差

        tilt_cost = 0.2 * (roll * roll + pitch * pitch)#歪的越凶，惩罚越大
        stand_gate = float(np.clip((upright - 0.65) / 0.35, 0.0, 1.0))#upright>0.65时，惩罚越小
        servo_zero_cost = stand_gate * 0.5 * float(np.sum(servo_angles * servo_angles))
        target_zero_cost = stand_gate * 0.2 * float(np.sum(self.target * self.target))
        height_cost = stand_gate * 5.0 * foot_height_error * foot_height_error
        body_velocity_cost = 0.01 * float(np.sum(self.data.qvel[0:6] * self.data.qvel[0:6]))
        servo_velocity_cost = 0.005 * float(np.sum(servo_velocities * servo_velocities))#foot是free_joint
        action_cost = 0.005 * float(np.sum(action * action))
        servo_motion_cost = 0.02 * float(np.sum((self.target - old_target) ** 2))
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

        goal_pose = (
            upright > 0.95
            and abs(roll) < 0.25
            and abs(pitch) < 0.25
            and np.max(np.abs(servo_angles)) < 0.12
            and abs(foot_height_error) < 0.02
            and np.linalg.norm(self.data.qvel[0:6]) < 0.25
        )

        if goal_pose:
            self.success_count += 1
            reward += 5.0
        else:
            self.success_count = 0

        terminated = self.success_count >= 50
        truncated = self.step_count >= self.max_steps
        info = {
            "pose": self.current_pose_name,
            "upright": upright,
            "foot_height_error": foot_height_error,
            "servo_angles": servo_angles.copy(),
            "goal_pose": goal_pose,
            "target": self.target.copy(),
            "success_count": self.success_count,
        }
        return obs, reward, terminated, truncated, info
