# 飞特 HD1910 平脚原地转身

[第三轮实机版 7998](../policies/hd1910-turn-fine-7998/README.md) 收录最终 ONNX、右摇杆控制补丁和地板、软垫复测方法。下文介绍首轮任务和校准流程。

`Mjlab-TurnInPlace-Flat-MicroDuck-HD1910` 用同一个策略学左转、右转和回中停稳。摇杆给出目标角速度，保持多久就转多久。需要定角度时，上层控制器还要测量航向变化并决定何时回中。

## 输入和适用范围

每 20 ms 运行一次策略。沿用行走模型的 61 维观测、14 维关节动作和 HOME，嘴部由策略之外的程序控制。使用普通脚掌和[飞特 1910 BAM M6](../src/mjlab_microduck/robot/hd1910/README.md)。质量和惯量仍用原 Microduck 仿真值。

| 观测下标，从 0 开始 | 部署时输入 |
|---|---|
| 0–47 | 沿用行走策略的 IMU、关节位置、关节速度和上一帧动作 |
| 48–49 | 前后和横移速度都固定为 0 |
| 50 | 偏航角速度，单位 rad/s，左正右负，限幅 ±1.5，摇杆回中写入精确的 0 |
| 51–60 | 头部和躯干命令保持 0 |

这个任务只训练平地转身。保留原行走模型处理平移，接入前要保证上层控制器能隔离平移输入。轮滑任务 `Mjlab-Spin-Flat-MicroDuck` 把相位写进速度槽，用的是另一种控制方式。此处只增加训练和仿真验证入口，未改 Studio 或真机策略切换逻辑。

## 训练和导出

在 `software/training` 目录使用 [README](../README.md) 中的 Python 3.12 和 CUDA 环境。先检查短训练的 `nan_state`、关节数和导出，再开始长训练。

```bash
task=Mjlab-TurnInPlace-Flat-MicroDuck-HD1910
uv run --frozen --with pytest python -m pytest -q tests/test_turn_in_place.py tests/test_hd1910_cfg.py tests/test_hd1910_rollout.py
uv run --frozen train "$task" --env.scene.num-envs 64 --agent.max-iterations 5 --agent.run-name turn_smoke
uv run --frozen train "$task" --env.scene.num-envs 4096 --agent.max-iterations 4000 --agent.run-name turn_v1
```

默认用 TensorBoard，日志和检查点在 `logs/rsl_rl/microduck_hd1910_turn/`。在该目录中选定一次运行，将下方的 `RUN_DIR` 换成实际路径。标准导出脚本把观测归一化写入 ONNX。

```bash
uv run --frozen python scripts/export.py "$task" --num-envs 4 \
  --checkpoint-file "$RUN_DIR/model_3999.pt" --onnx-file turn.onnx
uv run --frozen python scripts/eval_turn.py turn.onnx --trials 32 --seed 123 --save-traces
```

## 训练和评估设计

- 每 1–4 秒重采样一次。25% 的指令精确回中，其余在 ±1.5 rad/s 之间均匀采样。关闭通用任务的强制前进采样和强制大角速度采样。头部与躯干各有 80% 概率收到零命令，其他时候只做小范围扰动。
- 保留行走任务的直立、足部接触、动作平滑和域随机化。对世界坐标下的水平速度及偏航角速度误差做时间常数 0.25 秒的指数平均，惩罚持续偏移、反向转动和回中后继续转动。回中时增加腿部速度惩罚。
- 评估时用 ONNX Runtime 的 CPU 后端推理，动作送到 GPU 上的飞特 BAM 环境。保留传感器噪声、延迟和最终阶段的质心随机化，关闭外力推搡。每档独立采样 32 个环境，分别测 0、±0.3、±0.75 和 ±1.5 rad/s。每次先站 1 秒、保持指令 4 秒、回中 2 秒。用躯干四元数计算连续航向，处理跨越 ±π 的情况。
- 输出同名的 `.seed123.json`，可选保存含关节轨迹、终止标志和指令的 `.npz`。所有试次都计入分母，发生重置或出现非有限值即判失败。中位数和第 90 百分位只统计完整试次。

以下是本次筛选仿真检查点采用的试验阈值，实机表现还要另行验证。

| 指标 | 暂定通过条件 |
|---|---|
| 保持指令 4 秒的平均角速度误差 | 不超过 0.10 rad/s 和目标绝对值的 20% 两者中较大者 |
| 从开始给指令到回中结束，躯干相对给指令时的最大水平偏移 | ≤ 10 cm |
| 回中后相对松杆时的最大航向变化 | ≤ 15° |
| 最后 1 秒的航向极差 | ≤ 5° |
| 最后 1 秒相对该秒起点的最大水平偏移 | ≤ 2 cm |

## 低速微调和摇杆校准

小幅拨杆时，策略有时选择站着不动。可以从已有的转身检查点接着训练，把低速误差在总损失中的占比提高。下面的 `BASE_RUN` 是 `logs/rsl_rl/microduck_hd1910_turn/` 下的运行目录名。续训时 `--agent.max-iterations` 表示追加轮数。从编号 750 追加 2,250 轮，末次检查点编号为 2999。更改奖励后先独立做 64 环境、5 轮短训练。

```bash
uv run --frozen train "$task" --env.scene.num-envs 2048 \
  --agent.max-iterations 2250 --agent.run-name turn_tuned \
  --agent.resume True --agent.load-run "$BASE_RUN" --agent.load-checkpoint model_750.pt \
  --env.rewards.turn-bias.params.relative-yaw-gain 2.0 \
  --env.rewards.track-angular-velocity.weight 1.5
```

微调额外惩罚平均偏航误差的绝对值除以 `0.25 + |目标角速度|` 的结果，比例上限为 1.5。保留原有的回中、直立和漂移约束。

如果测得摇杆输入与实际转速之间有偏差，可以在标准导出的 ONNX 上生成独立的校准副本。用不同随机种子分别拟合和评估。

```bash
uv run --frozen python scripts/eval_turn.py turn.onnx --calibrate --trials 16 --seed 83
uv run --frozen python scripts/eval_turn.py turn.calibrated.onnx --trials 64 --seed 456 --save-traces
uv run --frozen python scripts/eval_turn.py turn.calibrated.onnx --sequence --trials 64 --seed 971
```

校准从 −1.5 到 +1.5 rad/s 每隔 0.1 取一档，根据左右两侧的实测转速中位数分别反求分段线性曲线。曲线固定原点，输入和输出都限幅到 ±1.5 rad/s。它只修改观测下标 50，位置在 ONNX 观测归一化之前，模型权重保持不变。校准曲线、来源哈希和种子写在 ONNX 的 `turn_calibration` 元数据中。**使用校准版时，外部只需提供原始目标角速度，不要重复应用曲线。** 这是仿真响应校准，地面摩擦和实际舵机响应会影响实机结果。

`--sequence` 连续测 15 秒。先站 1 秒，随后依次给出 +0.6、0、−1.2、0、+0.9、−0.45、0 rad/s，每段持续 2 秒。另一半环境反转所有指令的符号。各段都要达到对应的转速或停稳标准，整段水平偏移不超过 10 cm，期间不能重置。报告中的角速度按第一组的方向统一符号，方便合并统计。
