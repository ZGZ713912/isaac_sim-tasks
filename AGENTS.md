# Wheelleg 开发约定

- 从 [README](README.md) 找命令，从 [架构说明](docs/architecture.md) 找模块。涉及实车验收时查 [v3 合同](contracts/wheel_leg_acceptance_requirements_v3.json)。
- V37 是默认基线。修改训练参数时优先在 `configs/profiles/` 新建增量配置。V36、V37 继承前一版，修改父配置会影响后续版本。变更已有基线需说明预期差异并复核展开结果。
- 训练逻辑放在 `src/wheelleg/`，`scripts/` 只负责命令入口或独立工具。在 AppLauncher 启动后加载 Isaac 原生任务。新观测、奖励或课程尽量保留 CPU 可测试的计算部分。
- 模型、标定和第三方源码带有摘要校验。改动时核实来源、单位、关节顺序和受影响的导出接口。新训练从零初始化，冷恢复限同一托管会话。
- 运行 `CUDA_VISIBLE_DEVICES="" python -m pytest -q` 和 `python scripts/check_repository_hygiene.py`。原生环境改动再用 README 的预检命令验证，说明实际执行范围。
- 训练与导出写入新的 `runs/` 或 `outputs/` 子目录。保留已有检查点和运行中的源码快照。长期说明更新到对应文档，临时报告和曲线留在本地。
