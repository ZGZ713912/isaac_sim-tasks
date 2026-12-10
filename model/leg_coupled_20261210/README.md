# 轮腿耦合闭链与气簧联合辨识参数（2026-12-10）

基于 `V10-motion-tracking` 提交 `7aec16d7` 中的竖直悬空闭环回放辨识结果整理，使用四组实车采集（`left_large`、`right_large`、`left_turn`、`right_turn`）联合拟合，并在两条独立保留验证采集（`right_small` 小角度扫频、`right_turn_repeat` 多圈复测）上完成 1 kHz Isaac Sim 6.0 闭环验证。

## 辨识参数表

### 腿部驱动电机（顺序：`L_joint1, LL_joint1, R_joint1, RR_joint1`）

| 电机 | 附加惯量 (`kg·m^2`) | 静剥离摩擦 (`N·m`) | 动滑动摩擦 (`N·m`) | 粘性阻尼 (`N·m·s/rad`) | 力矩时间常数 (`ms`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `left_hip` (`L_joint1`) | 0.009670 | 2.5480 | 2.4331 | 0.0015 | 0.0214 |
| `left_knee` (`LL_joint1`) | 0.016724 | 2.5581 | 2.4227 | 0.0031 | 0.0214 |
| `right_hip` (`R_joint1`) | 0.009670 | 2.3790 | 2.1751 | 0.0023 | 0.0008 |
| `right_knee` (`RR_joint1`) | 0.014293 | 2.1355 | 1.9282 | 0.0014 | 0.0008 |

### 气簧机构（`L_spring_slide, R_spring_slide`）

基于 `model/gas_spring_20261112/gas_spring_model.json` 基础弹性力曲线：

| 侧别 | 力比例缩放 (`scale`) | 力偏置 (`N`) | 滑动副库仑摩擦 (`N`) | 轴向粘性阻尼 (`N·s/m`) |
| --- | ---: | ---: | ---: | ---: |
| 左侧 (`L_spring_slide`) | 1.01509 | 0.0 | 15.9845 | 205.70 |
| 右侧 (`R_spring_slide`) | 1.04674 | 0.0 | 16.6151 | 196.19 |

## 200 Hz 训练仿真实现边界

- **电机惯量与摩擦**：写入 PhysX 原生关节 `armature`、`static_friction`、`dynamic_friction`、`viscous_friction`，并关闭 Python 侧 `LegMotorFriction` 以免重复计算；`legs_act` 原生上限提升至 `60.0 N·m` 避免被动阻尼被提前限幅，电控指令仍严格限幅在 `±40.0 N·m`。
- **气簧弹性力与库仑摩擦**：弹性力按 `force_scale` 缩放施加于 `*_spring_slide`，控制器前馈仍保持已部署 RMCS 查表曲线（`13db9ada...`）；活塞封圈库仑摩擦写入 PhysX 滑动副。
- **气簧轴向粘性阻尼**：在 `200 Hz TGS 64/0` 下直接写入滑动副 `viscous_friction` 会因滑块质量极小导致数值失稳，训练环境改用经标定 CAD 闭链雅可比 $J_s(\Delta q)$ 精确投影到四主动轴的虚功阻尼力矩 $\tau_{\text{damp}} = -c_s J_s^T (J_s \dot{q}_{\text{leg}})$，动力学在 1000 Hz 下与滑块阻尼等价且在 200 Hz GPU 仿真下无条件稳定。

## 适用范围与局限

本参数由竖直架空无载荷工况辨识得到；落地承重摩擦、温度漂移、传动背隙与轮胎接地动力学不在本模型标定范围内，不得将其直接视为实车硬件安全包络。
