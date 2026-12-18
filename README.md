# VLN-Mem

将单目 SimpleVLN 与全景 PanoVLN 放在同一工作区，用于 R2R / RxR 导航和记忆机制研究。仓库根目录就是 VLN-Mem。使用 Linux 和支持符号链接的 Git 工作区。

```text
VLN_code/
  scripts/vln             统一命令入口
  scripts/research/       注意力头与记忆实验
  src/panovln/            模型、训练、轨迹生成、Habitat 配置
  src/simplevln/          DataProcess 和两阶段 SFT 模板
  eval/{panovln,simplevln}/  各自的评测实现
  tests/                  跨目录导入、模型与动作策略测试
VLN_docs/handoff/         协作流程与连接测试
VLN_data/                 checkpoints、panovln、simplevln
VLN_outputs/              eval、logs、train
```

## GitHub 同步范围

**只同步优化后的代码及其必要的配置、测试、依赖声明和使用说明。** 该约定适用于 Codex 和 Antigravity 的所有分支。

| 内容 | 存放位置 | 提交到 GitHub |
|---|---|---|
| 数据处理、训练、评测和统计分析脚本 | `VLN_code/` | 是 |
| 数据集、标注、场景、模型权重 | `VLN_data/` | 否 |
| 预测、轨迹、统计表、汇总 JSON、图表、日志、训练产物 | `VLN_outputs/` | 否 |

后两个目录只跟踪空的 `.gitkeep` 占位文件。数据和输出由各机器自行准备或生成。即使结果很小或仓库改为私有，也不提交原始文件或统计报告。交接时提供代码提交号和复现命令即可。

## GitHub 协作

[Codex 与 Antigravity 交接说明](VLN_docs/handoff/README.md) · [首次连接测试](VLN_docs/handoff/001-link.md)

## 本地检查

从根目录运行。当前 CPU 测试使用 Python 3.12，GPU 依赖请按各自上游说明单独安装。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pillow tqdm
VLN_code/scripts/vln test
VLN_code/scripts/vln annotations
```

annotations 从固定版本恢复 SimpleVLN 自带的 val_unseen 标注并验证 SHA256。已有清单时只校验。场景需另行获得授权并放在 VLN_data/simplevln/scene_datasets。PanoVLN 使用 VLN_data/panovln 下的 scene 和 general_vln_dataset，格式见 [配置](VLN_code/src/panovln/config)。两者通过相对链接兼容各自原有目录。

## GPU 评测

先按 [SimpleVLN 评测说明](VLN_code/eval/simplevln/README.md) 准备 vLLM 和 Habitat 两个环境。在服务端环境启动，再在评测环境执行第二条命令。默认单卡、单服务、单进程，连续评测 R2R 和 RxR。可设置 PASS_K、SPLIT_NUM 和 VLLM_NUM_SERVERS。

```bash
MODEL_PATH="$PWD/VLN_data/checkpoints/SimpleVLN" VLN_code/scripts/vln serve 1 1
VLN_code/scripts/vln simplevln baseline-01
```

按 [PanoVLN 说明](VLN_code/src/panovln/README.md) 准备模型与仿真环境。默认读取 VLN_data/checkpoints/PanoVLN，可用 MODEL_PATH 指定其他权重。示例每次限制 10 条轨迹。

```bash
TOTAL_MAX_EPISODES=10 VLN_code/scripts/vln panovln baseline-01 r2r
TOTAL_MAX_EPISODES=10 VLN_code/scripts/vln panovln baseline-01 rxr
```

结果写入 VLN_outputs/eval/模型/实验名/。不同权重、种子和策略应使用不同实验名，避免复用已有结果。训练沿用各自上游脚本，运行前需设置集群参数、缓存、模型和输出路径，建议输出至 VLN_outputs/train。

## 来源与范围

- [SimpleVLN](https://github.com/simplevln/SimpleVLN/tree/0216a1aa2d78e5f093595265d28bd90b29e0c87e) 选取数据处理、SFT 和评测，未引入 RL、RLPipeline。
- [PanoVLN](https://github.com/wangzhen-w/PanoVLN/tree/6b974ca638999231dc3bf480509a6cc35ed0cf09) 选取仿真、模型和训练组件，拆出评测并支持环境变量覆盖，未引入实机控制和展示网站。
- 上游 README 保留原始上下文，部分链接指向未引入的模块。PanoVLN 仓库级许可尚未确定。请在再分发前确认授权，并遵守组件许可、标注 NOTICE 和 Matterport 条款。
