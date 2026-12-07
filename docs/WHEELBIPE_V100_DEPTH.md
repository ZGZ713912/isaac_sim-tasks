# WheelBipe V100 深度相机预览

从 `dev/V100-depth-terrain` 工作树运行。图形窗口已使用 Isaac Sim 5.1 验证。可通过 `--python` 指定 Isaac 环境。

```bash
scripts/preview_v100_depth.sh --scenario up --distance .35 --speed .18
scripts/preview_v100_depth.sh --scenario down --distance .10
scripts/preview_v100_depth.sh --headless --scenario flat --frames 90
```

`up` 和 `down` 使用 20 cm 台阶，`--distance` 是镜头至台阶的初始水平距离。`--speed` 让固定腿姿的整车平移并在边缘前停止，可用来观察视野随接近距离的变化。此入口用于验证相机几何和点云，独立于策略训练。

车身采用 v2.0.2 原始 CAD 显示网格。安装面中心为 `base_link` 下 `(267, 0, −113) mm`，光心为 `(267, 0, −123) mm`，光轴下俯 30°。原生图像 848 × 480，安装后 848 像素方向朝上下，视场水平 58°、竖直 85°。深度为光心至命中点的直线距离。射线与真实 CAD 和地形三角网格计算遮挡。量程内的有效测量逐像素乘以均匀分布的 `1 + U(−0.02, +0.02)`，加噪后超量程也标为无效。

每 1/90 仿真秒采一张全分辨率深度图，窗口每三帧更新一次，实际刷新速度取决于机器。彩色点贴在有效像素命中的地形表面，暖色近，冷色远，颜色取自带噪深度。`--stride` 只控制显示抽样。输出目录默认在 `.opencode/report/v100-depth-terrain/`，包含 `scene.usda`、`coverage.png`、`depth.npz` 和 `receipt.json`。`depth.npz` 保存原生 `(480, 848)` 的测量及理想深度和带噪重建点，单位为米，无效深度为 `+inf`。

结合轮速、编码器和 IMU 的闭环仿真见 [V100 深度自动跳台阶](WHEELBIPE_V100_AUTO_JUMP.md)。
