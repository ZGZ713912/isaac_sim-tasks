# 轮腿装机阻尼辨识与回放

RMCS revision 10 录制固定膝形、固定髋开合和髋膝耦合运动。`scripts/identify_leg_damping.py` 用水平台架录包拟合装机损耗，`scripts/replay_leg_damping_isaac.py` 在同一 v2.0.2 闭链上回放独立采集。两条路径均绑定 `wheelbipe_real2sim_v20.json`，沿用其 v3.2 静态气簧曲线与执行器时序先验。需要对照 V11 的串联弹性模型时，可加 `--elastic-baseline`。

## 采集与拟合

在 RMCS 用 `prepare_leg_characterization.py --project damping` 分别生成左右腿采集包。每个包包含 `raw.csv`、`parameters.yaml`、`manifest.json`。水平录包用于拟合。独立日期或独立启动的验证录包使用 `--validation`，分别覆盖水平及竖直台架两侧。竖直工装使用实测车体坐标重力向量。安排温度接近的正反向采集，记录链条张紧和供电条件。慢速保持的静态负载可用 RMCS 负载项目单独复核。

以编码器连续角和独立反馈时钟估计速度、加速度与气簧杆速。MuJoCo 计算每个姿态的 CAD 惯性与重力项，并通过闭链雅可比投影到髋、膝输入轴。扣除这些项和静态弹力后，用非负约束拟合两台电机各自的库仑损耗、黏性阻尼与附加惯量，以及气簧侧压缩、回弹的等效杆速阻力。`--quadratic` 允许增加两个方向各自的二次杆速项。编码力矩作为命令输入，使用固定的 1 ms 名义驱动延迟。Coulomb 的 `0.05 rad/s` 只用于数值平滑，近零速黏滑需独立验证。

气簧杆速可由编码器和闭链几何估算。通过编码力矩间接得到的气簧侧等效阻尼包含未分离的密封和被动关节损耗。若验收要求绝对电机力矩和气簧本体阻尼，需同步标定电机输出力矩、气簧位移和轴向力。气簧台架可以用相同压缩量和杆速与装机回放交叉验证。独立量测也能检查链条弹性造成的编码几何偏差。

```bash
"$WHEELED_RL_PYTHON" scripts/identify_leg_damping.py \
  "$FIT_LEFT" "$FIT_RIGHT" \
  --output .opencode/report/leg-damping/candidate.json
```

## 独立回放与 5% 判据

```bash
OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 \
  "$WHEELED_RL_PYTHON" scripts/replay_leg_damping_isaac.py \
  "$VALID_LEFT_HORIZONTAL" "$VALID_RIGHT_HORIZONTAL" \
  "$VALID_LEFT_VERTICAL" "$VALID_RIGHT_VERTICAL" \
  --candidate .opencode/report/leg-damping/candidate.json \
  --require-pass --output .opencode/report/leg-damping/validation
```

闭环回放从每次采集的初态积分，使用原参考、独立反馈更新、同一套级联控制和限幅，实际编码力矩用于对照。`--mode torque_input` 直接重放记录的命令，可用于定位动力学误差。`--legacy-csv` 配合侧别及 `--stage` 可用旧版录包做基线诊断。独立验证以完整闭环采集评分，逐段输出曲线、NPZ 和 `result.json`。仿真步长默认 1 ms，`--physics-dt .0005` 可以复核离散步长对误差的影响。所有曲线共用记录的时间基准。

台架验收共 144 个工况，逐侧、逐夹具、速度、方向和运动几何评分。三个固定膝形姿态和两种耦合方向分别计入。速度档要求实测方向正确、具有至少 15% 的有效速度覆盖。膝开合及耦合运动的高速档还要求气簧杆速达到 `0.15 m/s`，至少覆盖该段 15% 的样本。任何一组缺测、失败或出现饱和、掉帧、跳帧、过大热漂移，都会在报告中单列。

每条角度、速度、编码力矩及气簧运动曲线的 NRMSE 和绝对残差 P95 均须小于信号尺度的 5%。角度、位移、力矩采用实测 P95−P05，速度采用实测绝对值 P95。尺度带预先固定的下限，角度 `0.02 rad`、电机速度 `0.44 rad/s`、杆位移 `0.002 m`、杆速 `0.003 m/s`、力矩 `1 N·m`。报告同时保留有量纲误差与尺度，便于区分近静止下的绝对误差和有运动时的动态误差。

候选仍需在独立接地录包复核。匹配低速和高速直行、变高、转向及适用的跳跃落地动作，分别检查腿部、车身和接触对应的曲线。台架结果限于录制的速度、姿态和温度，候选文件保持 `runtime_admissible=false`，等待整车验收后再考虑写入训练合同。
