# 托管训练与恢复

在训练机上安装项目后使用 `trainctl wheelbipe`。也可直接使用 `wheelbipe-trainctl`。不带子命令的 `trainctl` 保留驻留进程控制台，兼容已有训练。需要脱离项目环境的独立控制台时才使用 `python scripts/install_trainctl.py --prefix "$HOME/.local"`。

## 创建会话

以下例子在仓库根目录执行，使用当前完整源码树。长训建议指向独立、稳定的源码快照。初始化只记录文件路径、摘要、预算与参数，**不会复制整份训练源码**。运行过程中若修改被锁定的文件，将影响启动和恢复。

```bash
session="$PWD/runs/v37-managed"
trainctl wheelbipe init "$session" --source "$PWD" --python "$(command -v python)" -- \
  --training-profile v37 --task flat --num-envs 4096 --iterations 25000 --seed 107
trainctl wheelbipe status "$session" --json
```

初始状态为 `ready`。输出、恢复路径和会话绑定由控制器管理。确认训练资源可用后再启动。

```bash
trainctl wheelbipe start "$session"
trainctl wheelbipe watch "$session"
```

按 `q` 离开面板。用 `trainctl wheelbipe logs "$session" --lines 50` 查看最近日志。

## 选择暂停方式

| 操作 | 命令 | 结果 |
| --- | --- | --- |
| 暂停 | `trainctl wheelbipe pause "$session"` | 到更新边界保存并暂停，保留进程和显存 |
| 保存退出 | `trainctl wheelbipe release "$session"` | 核对暂停点后请求退出，等待进程释放显存 |
| 继续 | `trainctl wheelbipe resume "$session"` | 存活进程继续运行，正常停止的会话从完整保存点冷恢复 |

超时后用 `status` 检查实际状态。冷恢复保留模型、Adam、学习率、随机状态和课程时钟，重新建立物理回合与观测历史。普通 `model_*.pt` 用于评测或导出，不能代替完整恢复点。

会话目录中的 `session.json` 记录来源和预算，`source_manifest_*.json` 记录文件摘要。每次启动使用独立的 `attempts/<id>/train/`，其中包含训练回执、有效配置、TensorBoard events 和检查点。
