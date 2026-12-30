# Fail2Drive v2 单路线运行

适用于 `EP-Driver-Fail2Drive-v2` 工作区。先确认服务器代码已经包含 `config/pdm.json`、`config/pdm_prompts.yaml`、`src/nine_grid/pdm_topology.py` 和 `src/nine_grid/pdm_mpc_planner.py`。沿用 v2 的运行时 JSON，包含 `parameters`、`models` 和已有的 `runtime_profile` 或 `calibration_release`。保留原车辆控制器、限幅与反馈校验。控制器开发诊断配置不能作为正式测评配置。

## 1. 五组递进对照

通过 `--experiment-group 1` 到 `--experiment-group 5` 选择。各组共用路线、种子、规划频率、车辆、预测和评价方法。每组使用独立的新输出目录。

| 组号 | PDM 参数 | MPC | 势场 | 记忆与反思 |
| --- | --- | --- | --- | --- |
| 1 | 固定参数普通 PDM | 关闭 | 关闭 | 关闭 |
| 2 | 模型离散选参 | 关闭 | 关闭 | 关闭 |
| 3 | 模型离散选参 | 普通 MPC | 关闭 | 关闭 |
| 4 | 模型离散选参 | APF-MPC | 排斥和吸引 | 关闭 |
| 5 | 模型离散选参，反思可连续修正 | APF-MPC | 排斥和吸引 | 有效低分后检索并反思一次 |

- 第 1 组基于当前车道和合法相邻车道的真实中心线生成候选。每条路径使用0.2、0.4、0.6、0.8、1.0五个速度比例，固定采用F1跟车参数和D1加减速参数。IDM 仍根据前车、限速和停车线动态响应。第 2 至 5 组保留相同的基础候选，再加入模型调参生成的候选。
- 第 3 至 5 组都从本阶段最高分的 PDM 控制序列开始优化，满分跳过。第 3 和第 4 组使用相同的策略矩阵、目标车道、规划对象选择机制、跟车、道路边界和碰撞约束。第 3 组从目标函数及其导数中移除所有对象的排斥势场和引导点吸引势场，模型仍可通过 PDM 参数和策略调节运动。
- 第 5 组只在首轮择优后有效评分低于 0.85 时允许检索。BEV、OCC、八向交互图各取 Top1，按经验 ID 合并。同帧重规划复用预测与基础候选，只有修正后严格提分才采纳。
- 相邻对比依次考察模型调参、普通 MPC、联合势场、记忆辅助反思的增量。第 5 组与第 4 组的差异衡量记忆和反思的共同作用，不能单独估计两者各自的收益。

第 2 至 5 组需要配置 `models.fast`。第 5 组还要提供 `models.reflection` 和只读 `memory_read_dir`。两个模型角色均使用 Qwen3-VL-32B。组号自动设置后端、执行模式及触发策略，不能与 `--planner-backend`、`--execution-mode`、`--mpc-trigger`、`--mpc-threshold`、`--reflection-threshold` 或 `--reflection-parameter-mode` 混用。不指定组号时保留旧命令入口。

### 基础车道候选

常规规划在同一份地图与动作状态上枚举保持、左变道和右变道，每帧最多15条基础提案。检查范围包括真实相邻关系、允许跨越的共边、车体宽度、后继与导航方向、过渡段完整车身覆盖。慢前车、快速追近的后车和预计速度收益不参与普通变道预筛。右侧归道、导航必需右变道、右侧超车和静止障碍绕行分别核查。有限借道沿用临时通行权限和固定归道位置。

开始变道后，规划器保留源车道、目标车道和原导航上的过渡终点。目标失效或风险变化时允许中止或返回。只有下一物理帧的实控回执与获选控制包来源一致，数值流水线才提交该次规划状态。上一条实际获选控制序列按已过去的控制周期对齐后用于连续性比较。

模型可在绑定的合法车道内追加最多9条候选。常规横向偏移和速度比例分别在模型值附近取±0.5米和±0.2，反思时缩至±0.25米和±0.1，超界组合舍弃。进度参照来自同帧全部合规基础候选，反思和MPC复用该参照。旧配置中的`base_offsets_m`不再生效，`offsets_m`保留给模型离散选参。

## 2. 准备单条路线

下列 Bash 命令假设当前终端中的 `CONFIG` 已指向本机可读的 v2 运行配置。脚本默认仅预览，并在本地验证官方源码清单与路线 XML。实际运行前需确保专用 CARLA 的 39000 端口可用、39003 可供 Traffic Manager 使用，且没有另一项测评在同一世界运行。脚本不会管理模拟器或模型进程。

```bash
PROJECTS="/data/$USER/code/EP-Driver"
cd "$PROJECTS/EP-Driver-Fail2Drive-v2"
SDK_PY=$HOME/miniconda3/envs/ep-fail2drive/bin/python
NUM_PY=$HOME/miniconda3/envs/ep-driver-fail2drive/bin/python
F2D=$PROJECTS/fail2drive-devkit
SIM=/data/$USER/carla_fail2drive
ROUTE=fail2drive_split/Generalization_BadParking_1001.xml
GROUP=1
```

## 3. 先预览，再做开发验证

默认选择满分跳过优化。连续参数反思只在启用反思的组别生效。控制器与本地模型权重需要在正式连接时由 SDK 与数值工作进程进一步验证，预览无法验证它们。

```bash
prepare_f2d_route() {
    local purpose=$1 seed=$2 root
    CMD=()
    if [[ -z ${CONFIG:-} || ! -r "$CONFIG" ]]; then
        printf '%s\n' '请将 CONFIG 设为实际使用的 v2 JSON 文件路径。' >&2
        return 1
    fi
    case "$purpose" in
        development) root="$PWD/test/ep_pdm_mpc" ;;
        evaluation) root="$PWD/output" ;;
        *) return 1 ;;
    esac
    OUT="$root/G${GROUP}_${seed}_$(date +%Y%m%d_%H%M%S)"
    CMD=("$NUM_PY" scripts/run_fail2drive.py
        --fail2drive-root "$F2D" --simulator-root "$SIM"
        --evaluator-python "$SDK_PY" --worker-python "$NUM_PY"
        --config "$CONFIG" --routes "$ROUTE"
        --experiment-group "$GROUP" --planner-hz 10
        --seed "$seed" --purpose "$purpose" --output-dir "$OUT"
        --video --record)
    "${CMD[@]}"
}
prepare_f2d_route development 1001
```

预览成功并核对 `experiment_group`、`planner_backend`、`planning_policy`、路线、组别和输出路径后，执行下一条命令。开发模式运行一条完整官方路线，启用候选叠图。灰色、蓝色和橙色分别表示保持、左变道和右变道候选，紫色表示模型引导候选，绿色粗线表示最终所选轨迹。正式运行默认关闭候选图层。叠图不会送入模型或写回检索特征。

```bash
"${CMD[@]}" --debug-trajectories --run
```

## 4. 正式单路线

先按实验计划选择路线和种子。下面以同一条路线、种子 1 为例。每次调整 `GROUP`、`ROUTE` 或 `CONFIG` 后，重新执行预览以更新参数数组和输出目录。每次实际运行都需要新目录。

```bash
prepare_f2d_route evaluation 1 && "${CMD[@]}" --run
```

## 5. 核对轨迹和分数

世界每 0.05 秒反馈一次。每个 0.1 秒的控制段在数值模型中积分 5 次，实际世界对应 2 帧。默认每 0.1 秒重规划一次，可选 1、2、10 Hz。常规模型每仿真秒一次。有效非满分 PDM 候选（Q 小于 0.999999）每阶段最多优化一次。优化前后采用同一进度参照和预测包评分。仅第 5 组低于 0.85 的有效首轮结果可触发反思，同一决策窗口抑制重复事件，只有反思严格提分才替换。全零候选单列为最低风险选择。缺失有效评分时显式报告异常。

以路线 1001 为例，`$OUT/res/1001_res.json` 是官方检查点。下列文件位于 `$OUT/agent_runs/1001/pipeline/`。

- `pdm_stages.jsonl` 包含组号、势场开关、候选、两轮原始分差、触发原因及最终来源。势场开关表示本组是否配置势场。逐帧核查 MPC 是否实际执行时请查看 `mpc_triggered` 和 `mpc_status`。
- `plans.jsonl` 和 `quality.jsonl` 保存轨迹控制包、预测质量分项和基础参照。内部 Q 与官方成绩独立。
- `plans.jsonl`中`plan.diagnostics.pdm.base_directions`按方向记录可用性、原因和中心线坐标。`base_candidates`保留逐条基础提案的参数、生成状态、重复关系、分项、总分与是否最终获选。`reference_centerline`指向同帧`base_directions`中的方向键。`pdm_winner`标识送入MPC比较的PDM胜者，`selected`仅标识最终直接采用的基础轨迹。
- `base_direction_counts`按方向统计提案，`base_candidate_count_before_dedup`和`base_candidate_count_after_dedup`记录可生成控制序列的去重前后数量。`selected_lateral_behavior`、`selected_target_lane_id`和`selected_speed_fraction`记录获选PDM参数。若MPC获选，这些字段描述其初值，实际执行来源和控制由`final_source`及控制包确认。
- `reflection.jsonl` 和 `timing.jsonl` 保存反思选择原因及分阶段耗时。
- `summary.json` 在工作进程正常关闭后提供触发率、采纳率、原始增益及各项耗时 P95。
- `captures/<世界帧>/goal_overlay.png` 是对应观测帧的回放叠图。

模型推理、DINO 编码和轨迹优化耗时会影响实际运行速度。仿真频率无法直接换算为每秒实际处理的帧数。
