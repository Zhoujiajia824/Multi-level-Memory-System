# EP-Driver-NUPLAN 闭环测评

本分支基于 EP-Driver 的 `development-2.4.0-quality-refinement`。nuPlan 入口为 `scripts/run_nuplan.py`。文末保留原 highway-env 命令，两套环境分开使用。

## 服务器环境和数据

使用单独的 Linux Python 3.9 环境，先按 [nuPlan devkit v1.2](https://github.com/motional/nuplan-devkit/tree/nuplan-devkit-v1.2) 配置官方模拟器、地图依赖和 PyTorch。以下命令从本分支根目录运行。修改路径以匹配本机数据。若 SDK 已安装为 Python 包，可以省略 PYTHONPATH 设置。脚本直接引入本仓库 src，勿用 highway-env 的 Python 3.12 依赖覆盖该环境。

```bash
export NUPLAN_DEVKIT=/path/to/nuplan-devkit
export PYTHONPATH="$NUPLAN_DEVKIT${PYTHONPATH:+:$PYTHONPATH}"
export MAPS=/path/to/maps
export VAL_DB=/path/to/nuplan-v1.1/trainval
export TEST_DB=/path/to/nuplan-v1.1/test
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pip install -r requirements-nuplan.txt
python -m pip check
python -c 'from nuplan.planning.script.builders.simulation_builder import build_simulations'
```

地图根目录应有 `nuplan-maps-v1.0.json` 及对应城市和版本下的 `map.gpkg`。数据库目录应分别指向含验证日志和含测试日志的目录，支持递归扫描 .db。只用 SDK 的 DetectionsTracks、已观测历史、信号、地图、任务目标和公开路线。模型接收模拟自车当前的结构化 BEV 及环境文本，不读取原始车辆未来轨迹或未对齐相机图像。地图边界按原生同向相邻关系和共享边界判断，未推断地图未提供的标线颜色或类型。

| 参数 | 公开清单 | 场景 ID 数 |
|---|---|---:|
| `val14` 或 `val-14` | [tuPlan Garage Val14](https://github.com/autonomousvision/tuplan_garage/blob/b51d5d04fac1bd4389653b9ab2ff73ea88f435a3/tuplan_garage/planning/script/config/common/scenario_filter/val14_split.yaml) | 1118 |
| `test14-hard`、`test-14-hard` 或 `test-hard14` | [PlanTF Test14-hard](https://github.com/jchengai/planTF/blob/f54060850649710af8999c12d50598c8aeaa69aa/config/scenario_filter/test14-hard.yaml) | 272 |

两套清单各覆盖 14 类，不能用整套 trainval 或 test 的均分代替。仓库保存清单的来源版本、源文件校验值及场景 ID。清单名称只决定场景，闭环模式需另选。默认 `--challenge nonreactive` 回放周车，`--challenge reactive` 使用官方交互周车。两者分别运行、分别报告。

## 先预检，再单场景验证

省略数据路径时仅核对内置清单和配置。提供数据路径且不加 `--run` 会检查日志、地图文件和 SDK 实际筛出的 ID，不启动仿真，不调用大模型。数据缺失、重复或筛选结果与清单不符会报错。预检无法代替真实地图解码与闭环验证。

```bash
python scripts/run_nuplan.py --split val14 --db-dir "$VAL_DB" --map-root "$MAPS"
python scripts/run_nuplan.py --split test14-hard --db-dir "$TEST_DB" --map-root "$MAPS"
```

准备好后再运行单场景。使用 `--token` 的报告带有 `subset=true`，只用于检查接口和产物。每次运行使用新目录，指定的 `--output-dir` 必须不存在。

```bash
python scripts/run_nuplan.py --split val14 --db-dir "$VAL_DB" --map-root "$MAPS" --group G1 --challenge nonreactive --token fa20c34947a8558d --run
```

## 完整测评命令

以下命令会开始全量仿真，按实验计划各自执行。采用 SDK 顺序工作进程，每个场景重新初始化驾驶和预测状态。单场景运行异常由 SDK 记录并继续后续场景，缺失或失败的整批不发布有效总分。

```bash
python scripts/run_nuplan.py --split val14 --db-dir "$VAL_DB" --map-root "$MAPS" --group G1 --challenge nonreactive --run
python scripts/run_nuplan.py --split test14-hard --db-dir "$TEST_DB" --map-root "$MAPS" --group G1 --challenge nonreactive --run
```

## nuPlan 六组递进实验

Val14 和 Test14-hard 共用下表。用 `--group G1` 至 `--group G6` 选组，也可用数字 1 至 6。省略该参数时运行 G1。旧的 A0 至 C1 分组仅适用于文末的 highway-env 入口。

| 组别 | PDM 参数 | MPC 优化 | 反思 | 经验检索 | 与上一组相比检验的因素 |
|---|---|---|---|---|---|
| G1 | 固定 | 关 | 关 | 关 | 普通 PDM 基线 |
| G2 | 模型选参 | 关 | 关 | 关 | 常规模型调参 |
| G3 | 模型选参 | 普通 MPC | 关 | 关 | 连续轨迹优化 |
| G4 | 模型选参 | 势场 MPC | 关 | 关 | 风险排斥和局部目标吸引 |
| G5 | 模型选参 | 势场 MPC | 开 | 关 | 评分反馈与反思调参 |
| G6 | 模型选参 | 势场 MPC | 开 | 三通道只读 | 历史经验对反思的贡献 |

G1 使用固定的 PDM 采样配置，按当前交通和导航条件生成并评分多条候选。G2 至 G6 均保留这套基础候选，再根据模型选择的离散参数增加语义候选。G3 与 G4 的 MPC 共用相同的 PDM 初值、策略矩阵、跟车项、车体碰撞和道路规则约束。G3 在求解时跳过排斥势场和目标吸引势场的残差及导数。G4 至 G6 启用这两项。最终评分始终独立于势场代价。

G2 至 G6 需增加 `--models-config config/nuplan/models.example.json`。示例为本机 8003 端口的 OpenAI 兼容接口，常规与反思模型均使用 `qwen3-vl-32b`。按需在环境变量 `EP_PLAN_QWEN_KEY` 中提供密钥。使用私有地址时将本地配置放在被忽略的目录中。语义不可用时回到基础规划，比较实验时需核对模型失败和无效回答的比例。

仅 G6 需要 `--memory-read-dir /path/to/approved_memory --dino-dir /path/to/dinov2-base`。使用不含评测数据的已审核记忆库。需要真实权重和兼容的特征指纹，Git LFS 指针文件不能代替权重。G5 不加载记忆库或检索用 DINO 模型。

常规决策按仿真时间 1 Hz 更新，规划跟随官方场景回调（默认 10 Hz）。内部规划时域 3 秒，控制间隔 0.1 秒，内部积分间隔 0.02 秒。实际车辆由官方 TwoStageController 跟踪，下一轮使用模拟器反馈。期望速度初值 16 m/s，继续受道路限速和曲率约束。

G3 至 G6 默认仅在最优 PDM 有效得分低于 0.999999 时优化一次，保留优化前后的较优结果。`--mpc-trigger always` 可用于单独的触发方式对照。G5 和 G6 在常规择优后有效分数低于 0.85 时才允许同帧反思，同一决策窗口抑制重复事件。仅 G6 在此时执行三通道检索。两组反思默认都连续调整 PDM 参数，只有同帧重规划严格提高评分才采纳。可用 `--reflection-parameter-mode discrete` 单独对照。比较六组时保持触发方式、反思调参方式、场景清单和闭环模式一致。

## 检查报告

默认输出到 `outputs/nuplan/<时间>_<清单>_<闭环>_<分组>/`。运行时打印绝对路径。

- `selection.json` 和 `nuplan.yaml` 保存实际场景 ID、EP-Plan 配置和 SDK 配置。
- `ep_plan/<token>/` 保存规划、控制响应、模型、反思与分阶段耗时。出现适配异常时先检查 `failure.json`。
- `runner_report.parquet` 保存逐场景完成状态，`closed_loop_*_agents_metrics/` 保存分项，`aggregator_metric/` 保存官方聚合结果。`simulation_log/` 和 `.nuboard` 用于官方回放，回放环境需能导入本仓库 src。
- 先核对 `coverage.json` 中的 `complete=true`、`subset=false`、分组、挑战和场景数。启动器检查每个场景的总分及所选挑战要求的 8 个评分分项。只有覆盖完整的对应清单才能报告全量成绩。`official_score` 来自 SDK 聚合器，规划期间的 Q 仅用于候选择优和反思。

---

# 原 highway-env 运行指令与参数

> 当前版本使用公开导航几何和终端车道区域软偏好。动作意图只影响合法车道选择、配置参数与风险场，MPC对同一组物理约束求解。正式模式记忆库只读。

开发分支为 `EP-Driver`。所有运行指令在项目根目录执行；配置和命令中的相对路径均以项目根目录为准。

## 0. 克隆分支、权重与个人配置

先安装 Git LFS，并确保 GitHub SSH 认证已配置：

```bash
git lfs install
git clone --branch EP-Driver git@github.com:Zhoujiajia824/Multi-level-Memory-System.git EP-Driver
cd EP-Driver
git lfs pull
git lfs ls-files
```

`models/dinov2-base/` 保存本项目使用的 DINOv2 Base 权重和模型配置。执行 `git lfs pull` 后应取得实际模型文件，不能仅留下 Git LFS 文本指针；检索和写入记忆默认使用该本地目录，无需再次从模型站下载。其他已部署的快模型与反思模型通过服务调用，不包含在此权重目录内。

首次克隆后创建个人模型配置。已有 `config/models.yaml` 时跳过此步骤，避免覆盖个人设置。

Git Bash / Linux：

```bash
cp -n config/models.example.yaml config/models.yaml
```

PowerShell：

```powershell
if (-not (Test-Path -LiteralPath 'config/models.yaml')) {
    Copy-Item -LiteralPath 'config/models.example.yaml' -Destination 'config/models.yaml'
}
```

模板中的两个模型均为 `"off"`。`config/models.yaml`、测试、研究文档、验证脚本、记忆库及运行输出不上传；每台机器的模型地址和个人配置自行维护。下述运行指令使用已发布的三个脚本：`run_highway.py`、`check_environment.py`、`memory_admin.py`。

## 1. 环境

已有环境：

```bash
conda activate mulmem_highway
python -m pip install -r requirements.txt -c config/verified_dependencies.txt
python scripts/check_environment.py
```

新建环境：

```bash
conda env create -f environment.yml
conda activate nine_grid_highway
python -m pip install -r requirements.txt -c config/verified_dependencies.txt
python scripts/check_environment.py
```

`config/verified_dependencies.txt` 固定本机验证使用的核心依赖版本；本机实测 Python 3.12.13、CPU 推理。CUDA 服务器的驱动与 PyTorch 安装需单独验证。

## 2. 四场景：纯 MPC
### EP-Plan车道风险场与策略调制MPC

参数版本为`development-2.1.0-frenet-idm`。基础规划按L0/T0中性参数求解，保留导航、合法换道、跟车、归道和让行。高层语义只能选择当帧允许的组合、最多三个有序关注对象和一个局部目标。普通右换道、归道及右侧超越分别判断。

公开导航、真实车道中心线和经过核验的连接段提供方向、曲率、车道区域和进度。控制变量为30步加速度和前轮转角。优化器用自行车动力学积分、正则化Gauss-Newton SQP和OSQP，冷启动只生成一组控制初值，热启动移位上一周期的控制序列。终端偏好只惩罚车体超出目标车道的部分。

无安全解时只构造一组受变化率和非负速度限制的紧急制动，弯道保留曲率前馈。紧急状态单列，不能用作正常参照或经验。

跟车使用前后车外廓净距，期望值为`mpc.follow_min_gap_m + headway * v`。策略时距见`strategy.longitudinal`。速度上界同时考虑跟车时距和相对停车距离，欠距另有软代价。真实尺寸碰撞与终端可停车空间仍须独立验收。

每个候选节点都根据自车和预测对象的实体横向投影重叠情况更新前车。横穿与对向运动对象继续参与避碰和路权审计。`following.lead_ids`按初始与后续节点保存前车身份。

道路优先级审计在当前感知候选中冻结具有公开车道的车辆和自行车状态，独立于八向代表及模型关注筛选判断让行。规则通路由当前运动方向和公开后继几何确定，独立于预测器的后继选择。`road_rule_observations`绑定原帧、时间和坐标。`rule_observation_scope`分别记录路权对象与MPC优化对象。

### 周车运动预测

车辆和自行车以实测位置、速度与车身角为起点，CTRA-EKF只用于相邻观测的状态估计。自由运动按 `a(t)=a₀ exp(-t/τ)` 积分到速度为零或时域末端，再沿公开车道链的Frenet坐标推进。蠕行时只有实际位移和速度增长支持的正加速度才参与外推。反向运动或车道投影不可用时保留对象，按实测运动方向和衰减模型预测。行人沿用Singer模型，静态物体保持原位。

跟驰车在各预测步根据前后顺序、朝向及车体横向重叠选取前方对象。IDM限制下一步速度，各车只读取上一步的预测状态并同步更新。中心距计算计入双方车体投影，诊断记录外廓净距。自车仅以当前观测外推作为可能的前车。预测不读取周车隐藏路线、预设目标速度或自车待优化控制。主规划、独立参照和同帧反思复用同一份预测。

排队起步时，只有后车已前移、速度增长且自身有正加速度，才检查近处前车是否加速拉开间距。满足条件时用前车首步预测加速度和IDM舒适加速度的较小值提高衰减模型的速度上界，逐步跟驰仍由IDM限制。若扩展后的几何无法通过车道检查，保留原有预测。关联前车记录在`motion.release_leader_id`。

参数集中在`config/parameters.json`的`prediction.vehicle_motion`。在`predictions.jsonl`中，`motion`记录滤波和实际外推加速度，`idm`记录产生限速的前车与步数，`forks`记录后继选择和短期运动证据。每辆车只预测一条轨迹，路口、环岛分叉处缺少转向证据时可能选错出口。

对象分为三个集合：①车道范围集L：当前车道及当前位置可跨越同向邻道沿唯一连续中心线链前40米、后20米内的全部车辆、自行车、行人及明确道路障碍；②感知/预测集P：L与本帧BEV视口内全部当前车辆、自行车、行人的去重并集，BEV补充不要求位于可跨越车道；③优化集O：L与模型最多3个关注对象的并集。模型接收P的当前真值和因果历史，P中的动态对象全部进行运动预测，静态障碍只保留静态预测与几何。O中全部对象参与势场与实体碰撞约束，范围内被关注者增强原势场，不重复创建对象；L外的BEV对象未被关注时保留预测，不自动进入优化。八向每区域最近代表主要用于检索与角色展示，不再把L裁成最多8个。

轨迹质量评分与执行前审计检查P中的全部预测对象，独立于O的势场/优化约束选择；未关注的BEV对象也不会从独立碰撞审计中消失。正常计划执行前审计报警时重新求制动；无安全解仍按原约定执行单列的最小风险紧急制动，不标成正常安全解。`predictions.jsonl`保存完整P，计划和审计分别记录`prediction_actor_ids`、`optimization_actor_ids`及实际检查对象，便于核对。

`config/parameters.json`的`planning_objects`使用`lane-all-attention-planning-4.0`，默认`front_m: 40`、`rear_m: 20`、`adaptive_front: false`；该范围只定义L，沿允许车道链弧长计算。P的补充范围严格对应实际BEV矩形：自车坐标前70米、后30米、左右各25米，车身部分进入画面也纳入。当前渲染画布固定500×1000像素，修改配置文件中的`bev`数值不会自动改变既有画布。`conflict_horizon_s/conflict_margin_m`仅保留L内运动冲突诊断；它们和旧制动距离参数都不扩大L。感知范围、预测集合和优化集合分别归档，不能把配置频率或局部验收称为全场景安全证明。

MPC时域3秒、控制网格0.1秒、物理子步0.02秒。重规划频率可选1、2、10Hz，默认10Hz；同步模式计算完成后执行前10、5、1段控制。本分支在 `config/parameters.json` 改 `clock.planner_hz`，不提供CARLA运行入口。不要把1Hz误理解为第一项控制恒持1秒。

普通候选必须满足真实尺寸避碰、道路、实线、停车截面、限速和物理边界，并经0.02秒子步复核。日志使用`normal`和`emergency_brake`区分正常解和紧急制动。`safety_feasible`单列约束验收结果，紧急状态可能仍有风险。

四个模型/记忆开关都关时默认仍在1Hz构建BEV、OCC、检索八向和真实DINO，并计算独立无语义参照MPC、质量分和轨迹BEV。`diagnostics.enabled / dino` 为显式诊断开关，默认均true；诊断不打开模型、不读写记忆。真实DINO权重须已下载，不能用随机特征替代。

```bash
python scripts/run_highway.py --scenario highway --seed 1 --duration 30 --fast off --reflection off --no-retrieve --no-write-memory --live --video
python scripts/run_highway.py --scenario merge --seed 1 --duration 30 --fast off --reflection off --no-retrieve --no-write-memory --live --video
python scripts/run_highway.py --scenario roundabout --seed 1 --duration 30 --fast off --reflection off --no-retrieve --no-write-memory --live --video
python scripts/run_highway.py --scenario intersection --seed 1 --duration 30 --fast off --reflection off --no-retrieve --no-write-memory --live --video
```

原生画面青色线为当前实际计划；轨迹BEV与原始检索图分开。`plans.jsonl`保存参考身份、活动目标、筛选与例外理由、约束残差、密集几何检查和执行分类；`summary.json`分别统计制动、紧急、实际碰撞、到达与异常。`timing.jsonl`分别记录周车预测、MPC、表示、额外参照、质量、物理步进、显示录像和整体周期；配置10Hz不等于墙钟达到10Hz。新的有效目标可复用移位控制作为数值初值，必须重新积分、计价、验算；不能复用旧目标代价或旧状态轨迹。

本地确定性几何/协议和Highway检查不能代替真实模型或全部场景验收。未验证场景应查看紧急率、碰撞、违规、导航进度和计时，不以程序完成一轮认定规划成功。


近停车制动使用 `stop_control.py` 的离散释放包络，避免将加速度直接截为 `-v/dt` 造成jerk跳变。若当前速度与上一实际制动已导致jerk和非倒退无法共同满足，记录 `braking_release_conflicts` 并归类紧急；不把该冲突伪装为正常可行。

## 3. 配置两个模型

常规与反思均使用`config/prompts.yaml`的driving-decision-3.0和`config/parameters.json`指定的`qwen3-vl-32b`。服务端须已提供该模型名，地址和凭据使用个人配置。示例配置中的旧模型名在启动时被覆盖。

四部分回答格式（以下是空交通直路示意，数值仍须通过本帧道路校验）：

```json
{
  "scene": {
    "description": "自车沿直路行驶，当前输入没有其他交通对象。",
    "reason": "本车道可通行，已知导航要求继续前进。"
  },
  "decision": {
    "lateral": {"action": "T0", "reason": "当前没有换道需求。"},
    "longitudinal": {"action": "L0", "reason": "当前速度符合给定速度要求，前方没有已知通行约束。"}
  },
  "attention": [],
  "local_goal": {
    "delta_s_m": 40.0,
    "d_m": 0.0,
    "reason": "沿当前直路中心参考向前引导，保持现有行驶方向。"
  }
}
```

`delta_s_m`从原帧自车投影沿冻结参考向前，`d_m`相对同一参考中心，左正右负。原帧目标保留世界坐标，实际通过或失效时释放。L5允许目标为空并关闭吸引。

`attention`最多3项，每项只含`id`和`reason`，按数组顺序确定排名。只可选择`allowed_pairs`中的一组纵横向编号，程序二次验证当前道路、动作阶段和目标许可。无效语义退回同一个基础MPC。

旧经验仍按原存储协议读取。新经验在`answer.strategy`中保存纵横向编号，在原有说明中记录适用条件。没有策略字段的旧经验不补写历史决策。

本轮修改不自动覆盖实验目录中的配置副本。若命令使用 `--prompts-config "$EXP_ROOT/config/prompts.yaml"`，加载的仍是该实验副本；开始新的实验批次时明确选用新版，B/C等对比组保持同一提示词与协议版本。

指定另一份提示词文件（相对路径以项目根目录为准）：

```bash
python scripts/run_highway.py --scenario highway --prompts-config config/prompts.yaml --fast api --reflection api
```

从 `config/models.example.yaml` 创建个人配置后，编辑 `config/models.yaml`，分别填写 `fast` 和 `reflection` 的 `base_url`、`model`。`api` 表示官方 API，`server` 表示已部署的 OpenAI 兼容服务，`off` 表示关闭。两个角色可独立选择。请保持 `"off"` 的引号；不要将个人密钥写入文件或提交到仓库。

```yaml
fast:
  backend: "off"
  base_url: "https://服务地址/compatible-mode/v1"
  model: "实际模型名称"
  api_key_env: FAST_VLM_API_KEY
  timeout_s: 120
  max_tokens: 4096
reflection:
  backend: "off"
  base_url: "http://服务器地址:端口/v1"
  model: "实际部署模型名称"
  api_key_env: REFLECTION_VLM_API_KEY
  timeout_s: 300
  max_tokens: 4096
```

官方 API 的密钥通过环境变量设置，不写入配置文件。无鉴权的本地服务可以不设置密钥。

PowerShell：

```powershell
$env:FAST_VLM_API_KEY = '填写实际密钥'
$env:REFLECTION_VLM_API_KEY = '填写实际密钥'
```

Git Bash：

```bash
export FAST_VLM_API_KEY='填写实际密钥'
export REFLECTION_VLM_API_KEY='填写实际密钥'
```

只调用快模型，不检索、不写记忆：

```bash
python scripts/run_highway.py --scenario highway --fast api --reflection off --no-retrieve --no-write-memory --live
```

两个服务器模型，不检索、不写记忆：

```bash
python scripts/run_highway.py --scenario highway --fast server --reflection server --no-retrieve --no-write-memory --live
```

## 4. 记忆采集、检索和冻结库实验

新八向状态写入 `grid.npz`，保留原始双精度、对象身份和空/未知掩码；不再重复写 `grid.json`。检索对象距离使用数值数组，保持现有部分匹配公式和各通道Top1。旧JSON只读兼容，损坏NPZ不会静默回退。存储格式、3×3×16张量接口和离线库转换要求见 [八向数组存储说明](docs/eight_grid_storage.md)；正式离线库不会自动迁移。

检索或写记忆需要真实 DINOv2 Base 权重。默认使用仓库内的 `models/dinov2-base`，首次克隆后先执行 `git lfs pull`。使用其他本地目录时，在下列命令追加 `--dino-model "模型目录"`。纯基础诊断默认也加载DINO；只有显式关闭DINO诊断且检索、写入均关闭时才不加载。

DINO身份计算先按官方纯重命名规则统一注意力层的`query/key/value/output.dense`与`q_proj/k_proj/v_proj/o_proj`，再校验完整配置及全部张量的数据类型、形状和字节。相同Base权重在已验证的Transformers 5.10.2与5.22.2中得到同一指纹，无需改写当前离线库或重提特征；参数名规范化有冲突则报错。其他未知架构/权重差异仍不能混检。曾保存旧运行时指纹`181f…`的其他库不会自动改标签，须另做真实资产核验；当前正式离线库使用`7fdb…`，保持原文件与审核证据。

当前表示版本为 `bev-occ-grid-2.1`；NAVSIM白底、浅灰道路及对象配色，不绘制车道边界线和分割线，仅保留深灰虚线中心参考路径；历史轨迹采用鲜亮的同色系饱和度渐变。目标参考线与沿线距离标记只进入模型图和回放，不进入DINO特征图或OCC。模型用自车坐标读取当前候选的位置、实际速度、加速度和相对朝向。车道列表合并横偏、宽度、拓扑、限速和许可，`allowed_pairs`按纵向编号列出允许的横向编号。目标仍使用沿车道的Frenet坐标。模型文本中的运动量显示至两位小数，帧号、时间、参考身份和原始精度保留在程序及日志中。只有低分反思才附首轮输出、诊断摘要及命中的经验要点。

在线新经验须声明 `local-goal-frenet-1.0` 并保存原帧目标参考。离线回顾型经验通过独立只读适配器读取完整文本，不伪造在线模型答案或PDM验收。道路、运动或观测证据不足仅限制对应检索通道，未知保持未知；原帧、时间、资产哈希、版本、DINO身份及人工审核绑定仍须通过检查。未审核的`pending`记录不进入快照，冻结离线库不能作为在线写入库。被排除原因可在轮初 `memory_snapshot.jsonl` 和 `configuration.json` 查看。

BEV、OCC、八向分别在自身有效候选池中取最相似的一条，八向分数至少0.2的门槛仅约束八向召回；同一经验ID合并，最多返回3条，不补齐，不加权融合。某通道证据不足不会连带排除其他有效通道；有效0分与无证据分开记录。确认空场景可以是有效证据，遮挡未知不能当成空场景。以下参数在 `config/parameters.json` 修改，并随每轮配置保存；参数签名不兼容的通道不会静默混算。

| 检索参数组 | 开发默认值及含义 |
|---|---|
| `retrieval.minimum_grid_score` | `0.2`，仅限制八向通道，不阻止有效BEV或OCC参与各自排名 |
| `retrieval.require_all_channels` | 固定 `false`，各通道独立准入；旧配置显式设为`true`会报错 |
| `retrieval.per_channel_k / selection` | 固定 `1 / per_channel_top1`，BEV、OCC、八向各取第一名；同分按经验ID |
| `retrieval.merge_same_record` | 固定 `true`，同ID只向模型展示一次，保留全部命中通道；不补齐第二名，返回最多3条 |
| `grid_distance.cutoff_c` | `0.5`，部分匹配阈值；每个未匹配对象代价为其一半 |
| `grid_distance.min_joint_known_fraction` | `0.75`，八向共同明确比例下限 |
| `grid_distance.lambda_T / lambda_E` | `1 / 0.5`，道路和自车运动差异惩罚 |
| `grid_observation.empty_min_coverage` | `0.95`，无对象区域被确认空所需覆盖率 |
| `grid_observation.empty_unknown_area_tolerance_m2` | `0.25`平方米，空区覆盖计算的离散几何容差 |
| `occupancy_distance.min_common_known_fraction` | `0.5`，各类别共同观测覆盖下限 |
| `occupancy_distance.min_foreground_comparable_fraction` | `0.95`，本方已知前景在共同支持下的留存下限 |
| `occupancy_distance.empty_min_known_fraction` | `0.95`，整个OCC裁剪域确认双空所需本方覆盖率 |
| `occupancy_distance.min_union_area_m2 / area_tolerance_m2` | `0.01 / 0.01`平方米，面积有效性阈值及舍入容差 |

本版取消加权融合、融合分门槛和最终Top-K重排；旧 `weights / minimum_score / final_k` 配置会明确报错，请使用以上字段。`retrieval.jsonl`保存各通道有效性、排除原因、第一名及`matched_channels`，没有`fused`分数。检索策略版本为`bev-occ-eight-channel-top1-3.1`；允许只读加载3.0/2.0的兼容资产并按当前策略重算，不改写旧特征、教师回答或审核证据。各通道资格由`representation_channel_eligibility()`实际计算，不使用空函数或缺失值补零。仅自比较有效不代表跨场景一定命中。

以上为开发起点，不是已优化的检索参数。基础MPC使用前40米、后20米合法车道链对象。模型候选还包括BEV窗口内动态对象，车道链范围外的动态对象仅在被关注时加入MPC优化集。检索八向使用自身现有范围与准入规则。

空库采集，不检索历史：

```bash
python scripts/run_highway.py --scenario highway --fast api --reflection api --no-retrieve --write-memory --memory-mode collect --memory-write-dir outputs/memory_db/collection_01 --episodes-dir outputs/episodes/collection_01 --live
```

边检索边积累，读写同一个自定义库：

```bash
python scripts/run_highway.py --scenario highway --fast api --reflection api --retrieve --write-memory --memory-mode collect --memory-dir outputs/memory_db/experiment_01 --episodes-dir outputs/episodes/experiment_01 --live
```

冻结库主实验，只读、不写：

```bash
python scripts/run_highway.py --scenario highway --fast api --reflection api --retrieve --no-write-memory --memory-read-dir outputs/memory_db/frozen_01 --episodes-dir outputs/episodes/frozen_eval --live
```

读固定库，修正经验写入另一个库：

```bash
python scripts/run_highway.py --scenario highway --fast api --reflection api --retrieve --write-memory --memory-mode collect --memory-read-dir outputs/memory_db/frozen_01 --memory-write-dir outputs/memory_db/new_reflections --episodes-dir outputs/episodes/online_eval --live
```

常规决策不检索。每个控制周期独立求解首轮候选与无语义参照。首轮可执行、安全且有效评分低于0.7时才触发已开启的反思。检索开启时每通道各取Top1，按经验ID合并。反思在同一帧、同一预测包和首轮前状态上重算一次，安全可行且评分不降低时采用。正式模式只读。采集模式下，新增经验下一轮才可检索。

## 5. 批量运行与 seed

连续 50 轮，每轮固定 seed=20：

```bash
python scripts/run_highway.py --scenario highway --episodes 50 --seed 20 --seed-mode fixed --duration 30 --fast off --reflection off --episodes-dir outputs/episodes/fixed_seed
```

连续 50 轮，seed 依次为 1 至 50，开启模型、检索和积累：

```bash
python scripts/run_highway.py --scenario highway --episodes 50 --seed 1 --seed-mode increment --duration 30 --fast api --reflection api --retrieve --write-memory --memory-mode collect --memory-dir outputs/memory_db/highway_01 --episodes-dir outputs/episodes/highway_01 --live
```

将 `--scenario` 改为 `merge`、`roundabout` 或 `intersection` 即可运行其他场景。库不会按场景自动拆分。轮末等待已接纳的反思任务完成，再启动下一轮；忙碌队列满时拒收的新任务不会补跑。

## 6. 参数表

| 参数 | 含义与默认值 |
|---|---|
| `--scenario` | `highway / merge / roundabout / intersection`，默认 `highway` |
| `--episodes` | 轮数，默认 1 |
| `--seed` | 初始随机种子，默认 1；相同种子不保证模型回答或受墙钟预算影响的数值求解结果逐位相同 |
| `--seed-mode` | `fixed` 每轮同种子；`increment` 每轮加 1，默认后者 |
| `--duration` | 每轮最长仿真秒数，默认 30；不等于真实运行耗时 |
| `--vehicles` | 覆盖场景初始交通车辆数；匝道和环岛受原生交通模板数量限制，超出会报错；不删除地图静态障碍物 |
| `--spawn-probability` | 路口每仿真秒生成交通的概率；0 关闭生成 |
| `--fast`、`--reflection` | 分别覆盖模型配置：`off / api / server`；不指定则沿用models.yaml，纯MPC请显式off |
| `--retrieve / --no-retrieve` | 检索开关，默认关闭 |
| `--write-memory / --no-write-memory` | 入库开关，默认关闭 |
| `--memory-mode` | `collect / formal`，默认 `collect` |
| `--memory-dir` | 读写路径简写，默认 `outputs/memory_db/default` |
| `--memory-read-dir` | 独立读取库，优先于 `--memory-dir` |
| `--memory-write-dir` | 独立写入库，优先于 `--memory-dir` |
| `--dino-model` | 本地 DINOv2 Base 目录或模型标识；默认 `models/dinov2-base`，不接受随机替代特征 |
| `--episodes-dir` | 运行产物根目录，默认 `outputs/episodes` |
| `--prefix` | 本次批量 ID 前缀，默认含微秒的时间戳；重复 episode ID 会报错 |
| `--live` | 显示原生pygame窗口；同步模型调用期间仿真暂停，不改变求解预算 |
| `--video` | 原生物理子步50FPS保存 `video.mp4`，可与 `--live` 同用，叠加青色当前规划轨迹 |
| `--config` | 算法参数 JSON，默认 `config/parameters.json` |
| `--scenarios-config` | 场景与路线 YAML，默认 `config/scenarios.yaml` |
| `--models-config` | 服务配置 YAML，默认 `config/models.yaml`；首次克隆须由 `config/models.example.yaml` 创建 |
| `--prompts-config` | 系统提示词 YAML，默认 `config/prompts.yaml`；含 `fast.system` 与 `reflection.system`，启动时固定读取 |

编辑 `config/scenarios.yaml` 后直接运行；使用其他文件时指定：

```bash
python scripts/run_highway.py --scenario highway --scenarios-config config/my_scenarios.yaml --live --video
```

高速场景配置示例（其他场景的段落保留原配置）：

```yaml
highway:
  env_id: highway-v0
  lanes_count: 4
  vehicles_count: 12
  initial_speed_mps: 25
  desired_speed_mps: 25
  destination: "1"
  native:
    initial_lane_id: null
    ego_spacing: 2
    vehicles_density: 1
    screen_width: 1200
    screen_height: 300
    scaling: 11
    centering_position: [0.3, 0.5]
    show_trajectories: false
    real_time_rendering: false
```

| YAML字段 | 范围和含义 |
|---|---|
| `initial_speed_mps / desired_speed_mps` | 各场景初速度、软参考速度，单位m/s；后者不是硬速度上限，实际速度还受进度代价、弯道与道路限速影响 |
| `vehicles_count` | 初始周车数；匝道/环岛原生模板最多4辆；0不删除静态障碍 |
| `lanes_count` | 只用于高速，正整数 |
| `destination` | 原生道路图中的自车导航目的节点；不可达时报错 |
| `initial_longitudinal_m` | 可选，自车初始车道上的纵向位置 |
| `exit_distance_m` | 最后一段导航车道起点起算的目标纵向位置；最多取该车道长度减5米，高速不使用 |
| `spawn_probability` | 只用于路口，每仿真秒的生成概率，0—1 |
| `native.initial_lane_id` | 只用于高速，0起始；null由原生种子选择 |
| `native.ego_spacing / vehicles_density` | 只用于高速，原生初始间距及车流密度，正数 |
| `native.incoming_vehicle_destination` | 只用于环岛，null或0/1/2，原生入环交通目的选项 |
| `native.screen_width / screen_height` | 原生窗口和视频尺寸，至少64的偶数；不改变BEV尺寸 |
| `native.scaling` | 原生画面像素/米，正数；不改变物理道路 |
| `native.centering_position` | 自车在画面中的比例位置，两个0—1数值 |
| `native.show_trajectories` | 原生历史轨迹显示；不是未来MPC轨迹 |
| `native.real_time_rendering` | 原生显示是否按仿真时间限速；不能加速求解器 |
| `connection_boundary_clip_radius_m` | 公开连接口的边线适配范围，属于地图/规则研究参数 |

命令行 `--vehicles / --spawn-probability` 优先于YAML。未知字段或试图覆盖固定物理频率、连续控制类型会报错，不会静默忽略。有效配置及哈希保存于每轮 `configuration.json`。算法、坐标、地图适配和判定规则变动需同步理论稿。

## 7. 查看运行结果和记忆

每轮目录保存 `summary.json`（终止原因及统计）、`run.log`、`timing.jsonl`、`model_inputs.jsonl`、`model_outputs.jsonl`、`retrieval.jsonl`、`memory_snapshot.jsonl`、`predictions.jsonl`、`plans.jsonl`、`quality.jsonl`、`execution_audit.jsonl`、`frames.jsonl` 及 `captures/`。`timing.jsonl`区分表示、模型等待、预测、主MPC、参照和评分，明确管线计时范围；summary区分首次与后续MPC耗时和超期次数。入库经验的资产同时保留实际预测、规划与参照结果；反思通过后另存原帧重新规划验收结果。未启用的功能不一定产生对应日志。批量统计保存在输出根目录的 `*_batch.json`。

PowerShell 实时查看日志：

```powershell
Get-Content -LiteralPath 'outputs/episodes/实际轮次目录/run.log' -Wait -Encoding UTF8
```

列出库中可检索记录及被排除的记录：

```bash
python scripts/memory_admin.py --memory-dir outputs/memory_db/experiment_01 list
```

查看某条经验（将 ID 替换为 `list` 输出中的实际 ID）：

```bash
python scripts/memory_admin.py --memory-dir outputs/memory_db/experiment_01 show "经验ID"
```

人工确认错误后停用，保留原始资产与审计：

```bash
python scripts/memory_admin.py --memory-dir outputs/memory_db/experiment_01 invalidate "经验ID" --reason "已人工确认的错误原因"
```

停用结果对随后建立的轮初快照生效；已经运行的轮次保持其冻结快照。需要立即排除该经验时，应结束当前轮后重新运行。

## 8. 单目标与势场参数

参数集中在`config/parameters.json`。车道选择见`local_reference`，策略和兼容矩阵见`strategy`，关注、目标吸引和策略参数调制开关见`semantic_modules`。

| 单目标参数 | 初值及含义 |
|---|---|
| `local_goal.minimum_delta_s_m / maximum_delta_s_m` | `2 / 70`米，同时受原参考线覆盖限制 |
| `local_goal.passed_tolerance_m` | `0.001`米，真实自车中心的纵向通过容差 |
| `local_goal.projection_window_m` | `120`米，原参考线连续投影搜索窗 |
| `local_goal.attraction_weight` | `3`，单次首次到达吸引项的独立权重，开发起点 |
| `local_goal.longitudinal_scale_m / lateral_scale_m` | `20 / 3.5`米，同一冻结平滑车道参考上的弧长/横偏尺度 |
| `local_goal.potential_shift` | `6`，吸引能量减去的常数，不改变梯度或最优解 |
| `risk.classes.*.longitudinal_m / lateral_m / peak` | 机动车`20/6/8`、自行车`10/3/12`、行人`10/10/16`、道路障碍`12/4/8`；前两项为椭圆半轴（米），末项为无量纲中心峰值 |
| `risk.attention_increment` / `mpc.weights.risk` | `1 / 2`，关注倍率为`1+1/排名`，外围风险权重独立乘2 |

排斥场用自车中心与对象中心在同一冻结平滑车道Frenet参考上的差构成椭圆半径`rho`；`rho<1`时使用`S=1-10rho³+15rho⁴-6rho⁵`，中心到边界连续衰减，边界外为零。椭圆沿车道弯曲，不再按实体边界净距或矩形平台构建势场。势源取优化集O，即车道范围L内全部对象与模型最多3个关注对象的并集；L外关注对象允许向合法自车域内产生排斥影响。L内关注者按原排名增强，同ID只计算一个势源。场仅在该合法连续车道走廊内有定义；域外标无效，不能作为零成本捷径。

吸引项只计算一次。在冻结Frenet坐标中插值首次穿越目标截面的横偏，未穿越时使用终端横偏和非负剩余弧长。代价为`1.5*(lambda_s*H(es/20)+lambda_d*(ed/3.5)^2)-6`，其中H在单位区间内为平方，区间外为线性延拓。L5关闭吸引。跟车、让行、主动减速或法定停车时关闭纵向吸引。

## 9. 采集正式场景的离线记忆素材

`scripts/capture_highway.py` 读取与实验相同的参数和场景配置，由当前基础规划器实际驾驶。采集种子应与正式评测分开；不要将正式评测轮次用于补充其检索库。

在项目根目录的 Bash 终端执行，例如高速场景采集5轮、seed 1001–1005、每轮最多30秒：

```bash
python scripts/capture_highway.py \
  --scenario highway \
  --config config/parameters.json \
  --scenarios-config config/scenarios.yaml \
  --episodes 5 --seed 1001 --duration 30 \
  --output-dir "E:/datasets/highway_env/ep_driver_memory/captures/highway"
```

如果实验使用了冻结配置，将这两个配置路径替换为对应文件。其他场景将 `highway` 换为 `merge`、`roundabout` 或 `intersection`，输出目录也相应修改。追加 `--live` 可以观看；默认不打开窗口。每次运行创建独立批次，不覆盖已有采集。

每轮沿用离线工作台的原始输入格式：

```text
<批次>_<场景>_seed<种子>/
  run.json             # 配置、种子、来源和完成状态
  frames.jsonl         # 当时可观测的场景、实际执行状态与审计
  future_states.jsonl  # 独立保存完整对象真值，仅供离线审计
  native/*.png         # 原生RGB画面，无规划轨迹叠加
```

按真实控制步保存图像和状态（当前为10Hz），包括初帧和实际终帧；1/2/10Hz重规划均保留这些控制步。发生碰撞或到达终点会提前结束，不能把实际执行轨迹自动当作正确示范。中断或失败的轮次标记 `complete=false`，离线工具会跳过。

采集保留主规划、预测和执行安全审计；不调用视觉模型、检索或写记忆，不计算DINO、BEV/OCC/八向特征、额外参照规划或轨迹评分。无需模型配置和密钥，也不生成视频。

采集完成后，在现有离线工作台的整理/`prepare` 步骤直接选择 `captures` 目录；后续特征、教师总结和人工审核沿用原流程，无需转换格式。


### 在线对象范围与模型图像（2026-11-22）

车道范围L继续采用`lane-local-object-scope-1.0`和`lane-topology-role-assignment-1.1`：当前物理车道及当前位置可跨越的同向邻道，沿公开导航及唯一前后继链计算前40米、后20米。对象中心决定前后弧长范围，真实外廓决定是否占用车道物理宽度带；不使用圆形距离。道路可跨越证据只授权自车行驶，不限制BEV内来车进入感知集合。

`lane-plus-bev-dynamic-perception-1.0`定义感知/预测集P＝L＋实际BEV视口内全部当前车辆、自行车、行人，按ID去重。BEV范围固定前70米、后30米、左右各25米，随自车姿态旋转；以车身与矩形窗口相交判断，包含边缘部分可见对象。模型文字和关注白名单使用P，动态对象全部进行运动预测；只提供当前真值和因果历史，不读取隐藏路线或未来，不判断遮挡，不能将其解释为真实传感器感知。

`lane-all-attention-planning-4.0`定义势场与碰撞优化集O＝L＋模型最多3个关注对象。L内全部对象参与，不只八向最近代表；L外BEV对象被关注后进入O，L内被关注则按原排名倍率增强势场。L外未关注对象仍预测，质量评分及执行前审计检查完整P。八向槽外关注对象不伪造车道角色，也不授予逆行或跨实线权限。

CARLA围栏、护栏、墙、杆、灯牌不当作交通障碍物。`Static/Other`及任意家具不因语义标签自动准入；施工锥、临时路障、掉落物须精确类别证据且外廓进入L。地图停放车保持车辆类别；交通灯、停止线和公开路权作为规则保留。

检索八向仍按既有前70米、后30米和拓扑规则构建，在线40米/20米关系用于角色展示与规划范围说明。BEV/OCC/八向编码及三通道检索算法、距离指标和排名规则不变。模型BEV稀疏ID标签扩展到P的动态对象，仍受标签数量和防重叠限制；未画出ID文字不代表该对象未入模，实际列表以结构化输入为准。标签只进入模型图，无字DINO图不变；本次不要求整体迁移或重算既有离线记忆库，新经验正文可记录扩展候选。

highway-env每个低频模型源帧保存无规划叠加的原生俯视图，输入顺序为原生俯视图、BEV；前者世界x向右/y向下，自车不固定朝上，后者自车朝上。CARLA保持同帧六RGB拼图、BEV。所有图像绑定同一冻结帧，采图不推进仿真。`model_inputs.jsonl`记录实际入模ID、车道范围ID、BEV动态ID及范围外补充ID；完整原始快照独立留存。

本地离线检查：`python scripts/regression_model_perception_scope.py`、`python scripts/check_lane_object_scope.py`、`python scripts/check_model_object_scope.py`、`python scripts/check_highway_model_camera.py`。CARLA另有`python scripts/check_carla_object_categories.py`；离线通过不代替真实模型或服务器闭环实验。
