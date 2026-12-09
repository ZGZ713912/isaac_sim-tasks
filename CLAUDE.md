# 项目协作约定

本文件是 `isaac_wheeled_rl_train` 的长期开发协作约定，适用于本仓库及其建立的任务工作树。`AGENTS.md` 与 `CLAUDE.md` 内容必须逐字节一致（Claude Code 读取 `CLAUDE.md`）；修改后立即同步复制并运行 `python scripts/check_repository_hygiene.py`。本文件只写长期规则：PID、训练进度、操作回执和一次性运行结果一律放进本地 AI 目录。

## 1. 适用范围与权威顺序

- 适用范围：本仓库、由它建立的任务工作树，以及在其中进行的训练、评测、导出与文档工作。
- 权威顺序：用户当次明确指令 > 本文件 > `docs/` 下的专题说明 > 历史报告与旧记录。发现冲突时按最新用户指定执行，并在文末修订记录留痕。
- `AGENTS.md` 与 `CLAUDE.md` 是同一内容的两份镜像，只改一份视为未完成；卫生检查会校验二者一致。
- 规则确实过时时，先按现行规则完成当前任务，再单独提出修订；不得在任务中静默绕过约定。

## 2. 分支与版本迭代

- 新建版本分支统一 `dev/V<整数>-<用途后缀>`：`dev/` 之后必须以大写 `V` 加整数版本号开头，后缀用简洁的小写英文与连字符，**明确描述本次更新了什么**，例如 `dev/V10-motion-tracking`、`dev/V9-slope-step-down`。
- 分支名固定为 `dev/` + `V...`：不允许省略 `dev/` 直接建裸 `V...` 分支，也不允许 `codex/` 或其他前缀。2026-10-29 的 `dev/<用途>` 与先前不带 `dev/` 的写法均被本条取代；历史分支保留原名与出处，不改名、不改写历史。
- 新版本从明确的上一版本提交建立；交付前从该版本分支合并到 `main`，不跨分支挑选最好结果拼成一代。
- 提交信息使用 `type(scope): 说明`：`type` 取 fix/feat/perf/docs/test/refactor/chore；`scope` 用业务域（如 `wheelbipe`、`chassis`、`docs`）；说明写行为变化，不写「update」「fix bug」这类无信息文本。
- 一份工作树一个任务。用户指定单独工作树时，完成修改与验证、提交本任务范围、push 并核对远端提交、保存本地报告、清理本次工作树；不得清理其他工作树或用户的改动。

## 3. 训练接入：所有训练必须可暂停（trainctl）

- 所有训练入口必须接入 `trainctl` 的原进程协作暂停，这是新增训练入口的准入条件，不是可选项。
- 正式入口 `scripts/train_prone_motion.sh` / `.py` 自动注册，启动参数保持不变；其他 RSL-RL 入口以 `trainctl run --name <名字> -- <isaac-python> <脚本> [原训练参数]` 启动，并保留原有 tmux/supervisor 生命周期。
- 暂停语义：训练线程在采样或 PPO 更新的安全边界确认，保留显存、rollout、Adam、随机数、课程与仿真状态；继续时使用原 PID、原显存与内存中的状态。禁止用 `SIGSTOP`、`Ctrl+C` 或 checkpoint 重启冒充暂停。
- 退出 TUI 不改变训练状态；TUI 不提供停止或重启按键；控制器只支持单进程 RSL-RL，分布式训练明确拒绝。
- 配置预检、0-PPO 原生探针和只读评测不注册为 learner。
- 不热接管、不停止未接入控制器的既有进程；未接入的旧进程不能凭空获得暂停能力。
- Kaiser 上的轮腿入口是 `trainctl wheel-leg`（本机可用 `trainctl --host kaiser`），另一项目的控制台保持原样；Wheelbipe 的磁盘保存退出与冷恢复用 `trainctl wheelbipe`。操作细节见 `docs/TRAINCTL.md`，本文件只规定要求。
- 新增训练入口的接入清单：①启动后出现在 `trainctl list`；②暂停与继续各成功一次；③TensorBoard 出现 `TrainControl/pause_count`、`TrainControl/paused_seconds`、`TrainControl/active_seconds`；④暂停期间 PPO 不推进；⑤重开 TUI 仍能看到正确状态。任一项不满足即视为未接入。

## 4. 运行参数与实验纪律

- 实验差异一律通过命令行参数选择（task、`--num_envs`、`--max_iterations`、seed、保存间隔、device、headless、域随机化、`--physics-hz`、`--policy-hz` 等），不为单次实验修改脚本。
- `--checkpoint` 只用于 play 与只读评测。普通训练从全新 actor、critic 和空 Adam 开始；只有显式 `--resume` 可以在相同源码、物理与课程下恢复中断运行，原总预算不延长，输出必须使用新目录。
- 频率、网络结构与 PPO 工作量必须显式选择。禁止把 1 kHz 检查点静默迁移到 200 Hz；50 Hz 策略必须用 `--physics-hz 200 --policy-hz 50`。
- 输出目录必须是新目录；失败的探针不得 fallthrough 到 PPO，也不自动重试已停止的运行。
- 训练前先提交已验证源码与正式合同，再从该 commit 冻结源码部署；临时计划、启动回执、结果与归档 SHA 留在本地 AI 目录。不得把本地提交当作运行中的远端已部署版本。
- 不热改、不接管、不停止或重启未授权的进程；历史流水不构成新一轮启动或硬件动作的授权。

## 5. 训练设计与奖励审计

- 业务模块按领域职责使用通用命名（如 `rewards.py`），参考项目来源写进注释和正式说明，不作为模块名前缀。
- 先核对自有机械、执行器与命令边界，再定义速度、变高、自旋、地形、跳跃与落地的目标域；参考数值不直接照搬。
- 审计 reward 的实际量纲、核形状、过程与相位冲突。reward 上涨、CPU 预检、原生接线和零 PPO 探针都不能代替行为或实车验收。
- 技能按完整任务域、稠密过程目标、阶段性难度和分项验收设计；不得只用综合 reward 判定技能通过。
- 恢复学习状态与预算分别记录；回滚不退款，恢复点须含同合同的 actor、critic、optimizer、课程与随机状态。PPO iteration 指参数更新而非 episode，报告注明指标窗口与单位。

## 6. 指标与图表

- 训练曲线和图表数据统一使用 TensorBoard 记录与查看。
- 新增 reward、loss、性能或行为指标时，接入现有 RSL-RL logger 的 event 文件，使用稳定 tag 和明确的 step/单位。
- 默认用 TensorBoard 比较实验；需要静态图片时从 event 数据导出，不建立第二套曲线数据源。
- checkpoint、合同、评测判定、归档 manifest 与 SHA-256 回执继续承担机器可读的恢复与验收职责。
- TensorBoard 与 SSH 端口转发是独立监控进程，不能成为训练进程的生命周期依赖。
- Kaiser 训练的 TensorBoard 服务端运行在 Kaiser，直接读取远端 event；本机只保留 SSH 端口转发与浏览器访问。禁止在本机运行 TensorBoard；本机 6006 转发远端 6006，6007 属于另一项目实验，不得占用或停止。

## 7. 环境与运行

- 版本矩阵与安装步骤以 `docs/server_setup.md` 为准：Python 3.10/3.11、Torch 2.7.0+cu128、`rsl-rl-lib==2.3.3` 钉死；禁止混装 rsl-rl 3.x。
- 训练与评测使用 `scripts/resolve_isaac_python.sh` 解析出的解释器，或用 `--python` / `WHEELED_RL_PYTHON` 显式指定；不要用系统 Python 运行 Isaac。启动脚本已设置 `OMNI_KIT_ACCEPT_EULA=YES` 与 `OPENBLAS_NUM_THREADS=1`，不要在别处重复覆盖。
- 无 GPU、无 Isaac 时的纯 CPU 验证：`PYTHONPATH=src python tests/test_mdp.py` 等；CI 的单元、收敛、参考合同三套任一失败都算未通过。
- 环境不可用（如 `nvidia-smi` 失败、缺少 conda 环境、显存不足）时如实标注「未运行 / 未验证」；不得用代码检查、离线对照或构建成功代替训练、评测或实车结论。

## 8. 验收口径

- 长期能力清单见 `docs/WHEEL_LEG_ACCEPTANCE.md`，机器可读版本为 `contracts/wheel_leg_acceptance_requirements_v2.json`（v1 为历史严格口径）。必须逐项汇报全部既有能力，未测不算通过。
- 接地从实际自起完成后的站立段开始，翻倒与自起过程不计入；单次连续 ≤2ms 失载只作原始诊断，不单独判失败，超过 2ms 仍计入。不得把接触力 ≤2N 直接等同于明显离地。
- 自旋目标 100rpm、最低 80rpm，按实际车体转速测量且两个方向都测。
- 约 0.0625mrad（0.0036°）腿角 RMS 及其微小差异可忽略，不再单独判失败或追求名义减振；静止漂移约 1cm 内是优良目标，不是新的硬性淘汰线。
- 新实验从零开始，使用全新 actor、critic、空 Adam，不用旧策略做 teacher 或 donor；只有显式 `--resume` 可以在相同源码、物理和课程下继续原实验。
- 域随机化入口为 `contracts/wheel_leg_randomization_study_v2.json` 与 `docs/WHEEL_LEG_RANDOMIZATION_V2_20261026.md`：腿 P/D 与气弹簧系数固定 1、独立惯量最终 ±6%、IMU 固定偏角缩至旧停止阶段的 1/3、删除 IMU 晃动，其他旧停止阶段范围保留。v1 与旧 gap 只作历史复现，禁止叠加旧 gap 覆盖；配置预检不等于原生或鲁棒性通过，未验证的强度不能称最优或实车包络。

## 9. 机械与部署口径

- 机构为两台 DM 髋电机、两台同型号 DM 膝电机、两台 M3508 轮电机；腿经 1:1 外部链传动到同轴嵌套输出。安装位置为前膝、后髋，功能轴仍按髋输入/膝输入绑定。
- 六轴由 PC 侧位置/速度反馈计算力矩；DM 模式 A 使用 `control_torque`，策略的位置/速度目标是 PC 内部量，不改用电机内位置 PD。
- 大小腿夹角不变时，同侧两主动输出轴等增量随动；大腿对车体角不变时，改变夹角只需膝驱动轴转动。相对膝角不等于膝电机轴角。
- 功能轴、驱动口与数值标定分别记录；零位、符号、传动比、反馈/力矩参考端和实测曲线不凭安装位置猜测。
- 当前实车 RMCS 与新训练 v2 control 的轮端减速比为 15.62，左右相同且只换算一次；轮端软件帽为 ±4.5 N·m。旧 v1、模型 manifest 与录包保留 15.8 来源，轮侧先验不等于实物标定。机械内角域 40°–110°，110° 是电机零参考。
- 普通上阶只给持续前进速度，由策略协调抬身与收腿，不增加 manual/laser STEP 或定时 `height_cmd`；主动跳跃与台阶跳各自使用显式请求协议。真实地形与接触只用于奖励和验收，不得进入 actor 或命令状态机。
- 髋膝与轮速的协同、非常规倒地、脚本后的 RL 接稳与后续运动都是长期要求。脚本/混合段排除 PPO，但保留物理、通信与执行器前史。
- 气簧外推、右侧对称、轮载荷力矩与辨识范围外摩擦都是假设，不是硬件验证；零 PPO、仿真回放或合同认证不授予硬件动作权限。

## 10. 文件归属与 Git

- 仓库根目录固定使用 `.codex/`、`.opencode/` 和 `.gemini/` 作为相应 AI 工具的本地工作目录；三者整体忽略，不提交内容，不添加 `.gitignore` 例外，不使用 `git add -f` 绕过。
- Codex 报告使用 `.codex/report/<主题>/`，OpenCode 报告使用 `.opencode/report/<主题>/`，Gemini/Antigravity 报告使用 `.gemini/report/<主题>/`。图表、原始评测、日志、回执、临时计划、审查记录、运行流水及其 JSON/CSV/NPZ 等关联数据随报告保存；临时脚本放各自 `scratch/`，导出包与检查点放各自 `artifacts/`，缓存与外部工具放各自 `cache/` 或 `tools/`。
- `docs/` 只接收经过整理、长期维护的系统说明、架构、接口、使用指南和正式验收要求；一次运行的结果、调查、计划与交接报告即使也是 Markdown，也留在本地 AI 目录，README 不链接这些本地报告。
- 根目录 `README.md` 是项目入口；`AGENTS.md` 与 `CLAUDE.md` 只保存长期协作规则。许可证和第三方声明按来源保留；源码/模型旁长期维护的 README、正式资产认证必需的说明及第三方声明按来源保留，其他 Markdown 说明归入 `docs/`。
- `src/`、`scripts/`、`tests/`、`contracts/` 与机械源模型继续保存可维护源码、测试、正式合同及运行必需的模型参数/认证元数据。AI 生成身份本身不决定是否提交；用途是报告、过程记录或生成输出的内容必须留在本地。
- `models/`、`reports` 和 `.codex/reports` 是兼容旧入口的本地别名，实际内容保存在 `.codex/artifacts/` 或 `.codex/report/`；新增命令直接使用本地 AI 目录。
- 提交前运行 `python scripts/check_repository_hygiene.py`；本地钩子用 `git config core.hooksPath .githooks` 启用；CI 检查整个 Git 索引，拒绝已被强制加入的本地产物。
- Markdown 默认被忽略，只放行 `README.md`、`AGENTS.md`、`CLAUDE.md`、`docs/**` 与许可证/声明文件；新增根目录 Markdown 必须同时修改 `.gitignore` 与卫生脚本的放行名单。
- 已进入提交的报告须保留本地可恢复原件，再从跟踪与历史中移除；历史改写先做仓库外备份并保存旧/新提交映射，远端协作同步单独明确范围。

## 11. 提交前自查清单

- 分支名符合 `dev/V<整数>-<用途后缀>`，后缀能说明本次更新。
- 训练入口已接入 `trainctl`（或明确说明为何不涉及训练），实验差异全部走 CLI 参数。
- 报告、图表、日志、检查点与导出包都在本地 AI 目录，没有被暂存。
- 新增或改动的指标已接入 TensorBoard event，并有稳定 tag 与单位。
- 涉及观测、动作、控制或接口的改动已同步 `contracts/` 与 `docs/`。
- `python scripts/check_repository_hygiene.py` 通过，`AGENTS.md` 与 `CLAUDE.md` 一致。

## 12. 修订记录

- 2026-10-01：禁止在本机运行 TensorBoard，改为 Kaiser 服务端 + 本机 6006 端口转发。
- 2026-10-26：固定轮腿能力清单与验收口径，当前以 `contracts/wheel_leg_acceptance_requirements_v2.json` 为准。
- 2026-10-29：曾用 `dev/<用途>` 命名新分支，已被 2026-11-14 规则取代。
- 2026-11-01：统一到主开发分支，v4 默认 100 Hz 策略、200 Hz 物理与逐物理步反馈 PD；显式 `--resume` 与 50 Hz 必须命令行选择。
- 2026-11-02：所有训练须支持 `trainctl` 原进程暂停/继续。
- 2026-11-04：确定文件归属、本地 AI 目录与提交卫生规则。
- 2026-11-14：新版本分支统一 `dev/V<版本号>-<用途后缀>`（`dev/` 前缀不可省略），并新增 `CLAUDE.md` 镜像。
- 2026-12-10：新增 `.gemini/` 作为 Gemini/Antigravity 的本地工作目录并纳入 `.gitignore` 与仓库卫生检查。
