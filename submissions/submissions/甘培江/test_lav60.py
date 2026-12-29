"""LAV60 执行器通道辨识（第 9 周进阶选做，开环、不超过 30 行）

用法：把本脚本放在 LAV60-platform 同一级目录（内部含 LAV60/scene.xml）后
      python test_lav60.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

D = Path(__file__).resolve().parent
ROOT = next(p for p in (D / "LAV60-platform", D / "LAV60-platform/LAV60-platform") if (p / "dynamics").exists())
sys.path.insert(0, str(ROOT))
from dynamics.params import VehicleParams  # noqa: E402

p = VehicleParams()
print(f"cT={p.cT:.6e} N/RPM^2  单桨最大推力={p.max_thrust_per_rotor:.3f} N  mg/4={p.hover_thrust_per_rotor:.3f} N  "
      f"悬停转速={p.hover_rpm:.1f} RPM  推重比={4 * p.max_thrust_per_rotor / (p.mass * p.g):.3f}")
m = mujoco.MjModel.from_xml_path(str(ROOT / "LAV60/scene.xml"))


def fly(spin=0.0, thrust=0.0, torque=0.0, steps=200):
    """开环保持 2 s，返回 (高度, 偏航角[deg])。"""
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)  # 复位到 keyframe "hover"
    for i in range(4):
        d.actuator(f"rotor{i+1}_spin").ctrl[0] = spin
        d.actuator(f"rotor{i+1}_motor").ctrl[0] = thrust
        d.actuator(f"rotor{i+1}_torque").ctrl[0] = torque
    for _ in range(steps):
        mujoco.mj_step(m, d)
    w, x, y, z = d.sensor("base_framequat").data
    return d.qpos[2], np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


print(f"A 只给 spin = 悬停转速 {p.hover_rpm * np.pi / 30:.1f} rad/s  -> 高度 {fly(spin=p.hover_rpm * np.pi / 30)[0]:.3f} m")
print(f"B 只给 motor = mg/4 = {p.hover_thrust_per_rotor:.3f} N      -> 高度 {fly(thrust=p.hover_thrust_per_rotor)[0]:.3f} m")
print(f"C motor + torque = +0.01 N*m 四桨同向         -> {tuple(np.round(fly(thrust=p.hover_thrust_per_rotor, torque=+0.01), 3))}")
print(f"D motor + torque = -0.01 N*m 四桨同向         -> {tuple(np.round(fly(thrust=p.hover_thrust_per_rotor, torque=-0.01), 3))}")
