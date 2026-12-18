# HD1910 平脚原地转身 · 第三轮 7998

[下载最终 ONNX](turn-fine-final.onnx) · [模型 SHA-256](SHA256SUMS) · [右摇杆控制补丁](control69.patch) · [GameSir Nova Vision 映射](gamesir-nova-vision.json)

模型适用于 HD1910 平脚版。已在一台实机上使用右摇杆完成转身测试，操作者反馈效果正常。没有对这次实测的转角、抬脚高度或失衡次数做定量统计。

## 模型来源

[第二轮 TurnStep](../../src/mjlab_microduck/tasks/microduck_turn_step_env_cfg.py) 在硬地和模拟软垫上训练 5,000 轮，奖励整脚抬起、另一只脚承重和交替落脚。[第三轮 TurnFine](../../src/mjlab_microduck/tasks/microduck_turn_fine_env_cfg.py) 从 `model_4999.pt` 继续训练 3,000 轮，增加小幅转向、短拨回中和步幅约束。训练日志从 4999 计到 7998。

最终策略由 [export.py](../../scripts/export.py) 从 `model_7998.pt` 导出，包含观测归一化，直接使用导出结果。仓库仅收录本次部署的 ONNX，未包含用于续训的 PyTorch 检查点。

## 右摇杆与控制程序

沿用 [61 维观测和 14 维动作](../../docs/hd1910-turn.md)，控制频率 50 Hz。偏航指令写入观测下标 50，其他命令槽为零。平脚行走模式下，左杆回中且没有头身动作时，右摇杆横轴 `RX` 单独控制转身。左拨为正，右拨为负，最大幅度为 ±1.5 rad/s。回中首帧给零速，连续回中约 1 秒后切回行走模型。指令值与机身实测角速度可能不同。

[补丁](control69.patch) 对应 [control.69 源码版本 4d60c300](https://github.com/fanhao375/microduck/tree/4d60c300c6d271feaafe75aa9b342cae42b4b9fe)，已包含第三轮的模型校验。它为 `robotd` 增加独立的 `flat_turn` 模型，路径由 `MICRODUCK_FLAT_TURN` 指定。原行走模型继续处理平移与混合输入。加载器同时核对行走和转身模型的 SHA-256。手柄配置仅对应上述型号，横轴为代码 2，中点 128，死区 0.1，绑定 `walk_yaw`。保留十字键原有功能。

## 校验和仿真复测

在 `software/training` 目录使用[训练环境](../../README.md)。以下命令校验文件，复制到本地评估目录，并在两种地面上回放。输出留在 `artifacts/`。

```bash
release=policies/hd1910-turn-fine-7998
(cd "$release" && sha256sum -c SHA256SUMS) || exit 1
mkdir -p artifacts
out=$(mktemp -d artifacts/turn-7998.XXXXXXXX) || exit 1
model="$out/turn-fine-final.onnx"
cp "$release/turn-fine-final.onnx" "$model"
export PYTHONPATH="$PWD/src:$PWD/scripts"
for surface in floor mat; do
  uv run --frozen python scripts/eval_turn.py "$model" --surface "$surface" --seed 97031 --trials 32
  uv run --frozen python scripts/eval_turn.py "$model" --surface "$surface" --seed 97031 --trials 32 --sequence
  uv run --frozen python "$release/stick.py" "$model" "$surface" "$out"
  uv run --frozen python "$release/repeat.py" "$model" "$surface" "$out"
done
```

[固定输入与连续换向](../../scripts/eval_turn.py) 统计转角、漂移和回中表现。[短拨与长拨](stick.py) 比较 10 档摇杆幅度，[独立复测](repeat.py) 在 5 档幅度下每方向各运行 128 次。软垫接触参数未经实物标定。
