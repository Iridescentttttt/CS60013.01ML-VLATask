# OpenVLA-7B LoRA × SimplerEnv × WidowX

机器学习课程 **B 类**作业。Base 是公开模型 `openvla/openvla-7b`。Final 是 v20 的 train-acc LoRA adapter。闭环评测使用 SimplerEnv WidowX Visual Matching 的 even10 布局。

完整分析见 [`docs/实验报告.md`](docs/实验报告.md)，PDF 见 [`docs/实验报告.pdf`](docs/实验报告.pdf)。逐 episode 结果在 [`final_results/`](final_results/)。

## 最终结果

正式评测清单：`config/eval_states_vm_layouts_even10.json`。官方 Visual Matching 24 宫格中取偶数 `episode_id`，再去掉 2 和 4，留下 **0、6、8、10、12、14、16、18、20、22**。每个任务 10 次，T1 / T2 共 20 次。布局按编号奇偶选定，不按成功率筛选。

B-SimplerScore 为两个任务成功率的平均，再乘 100。

| 模型 | 训练要点 | T1 勺子 | T2 茄子 | B-SimplerScore |
| --- | --- | ---: | ---: | ---: |
| Base | 未做本次微调 | 2/10 | 1/10 | 15.0 |
| v1 | 不过滤，LoRA 过大 | 0/10 | 0/10 | 0.0 |
| v3 | 关键词 + 删发呆帧，小 LoRA | 1/10 | 2/10 | 15.0 |
| v4 | 与 v3 相同轨迹，保留发呆帧 | 0/10 | 0/10 | 0.0 |
| v5 | 放置类数据放大，仍是离散 token | 0/10 | 0/10 | 0.0 |
| v6 | 同一份 v5 数据，OFT 连续 chunk | 4/10 | 1/10 | 25.0 |
| v15 acc | 公开 blogger LoRA，全量 Bridge，保留发呆帧 | 0/10 | 0/10 | 0.0 |
| v18 trainacc | 同一套 LoRA，全量 Bridge，删发呆帧 | 1/10 | 1/10 | 10.0 |
| **Final（v20 trainacc）** | 从 v18 接着训，任务子集 + 仿真成功帧 | **7/10** | **4/10** | **55.0** |

相对 Base：T1 +50.0 个百分点，T2 +30.0 个百分点，平均分 +40.0 个百分点。v20 的权重按训练动作 token 准确率保存，even10 分数没有参与这次选择。

## ECoT 对照

另一条线在 `../agent/`：公开的 Embodied-CoT（`Embodied-CoT/ecot-openvla-7b-bridge`）以及本次 LoRA。每一步先写出 TASK / PLAN / VISIBLE OBJECTS / SUBTASK / MOVE，再出 7 维动作。even10 清单与上面相同。**提交的 Final 仍是 v20，不是 ECoT LoRA。**

| 模型 | 训练要点 | T1 勺子 | T2 茄子 | B-SimplerScore |
| --- | --- | ---: | ---: | ---: |
| ECoT Base | 公开 Bridge CoT checkpoint，本次未微调 | 3/10 | 0/10 | 15.0 |
| ECoT LoRA | rank 8，只打 `q_proj`/`v_proj`，step 550 早停 | 0/10 | 0/10 | 0.0 |

ECoT Base 的勺子成功布局是 6、8、20；茄子 10 次全失败。LoRA 的 T1 layout 12、14、16、20 因推理服务 HTTP 500 中断，其余 16 次跑满 60 步后失败，20 次均未成功。视频在 `final_results/ecot_base/` 与 `final_results/ecot_lora/`。

```bash
# Base
cd ../agent
CUDA_VISIBLE_DEVICES=1 bash scripts/run_ecot_even10.sh

# LoRA（合并权重在 models/ecot-bridge-lora）
CUDA_VISIBLE_DEVICES=1 MODEL=models/ecot-bridge-lora LABEL=ecot_lora \
  bash scripts/run_ecot_even10.sh
```

## 怎么运行

两个环境：

- 模型：`/home/lizhenkai/anaconda3/envs/openvla/bin/python`
- 仿真：`/home/lizhenkai/anaconda3/envs/simpler_env/bin/python`

Base 放到 `models/openvla-7b`，来源 <https://huggingface.co/openvla/openvla-7b>。Final adapter 见 `checkpoint_link.txt`。Bridge 分片在 `data/`，不进 Git；清单在 `artifacts/`。

复现 even10 短名单（GPU 1，不占正在训练的卡）：

```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/run_final_even10.sh
python scripts/summarize_final_even10.py
```

只评 Final：

```bash
MODEL=models/openvla-7b-bridge-lora-v20-trainacc \
LABEL=v20_trainacc \
SERVE=scripts/serve_openvla.py \
CUDA_VISIBLE_DEVICES=1 bash scripts/run_b_eval_even10.sh
```

训练命令（按故事顺序，不必全跑）：

```bash
bash scripts/run_b_openvla.sh          # v1
bash scripts/run_b_openvla_v3.sh       # v3
bash scripts/run_b_openvla_v4.sh       # v4，发呆帧消融
bash scripts/run_b_openvla_v5.sh       # v5
bash scripts/run_b_openvla_v6.sh       # v6 OFT
bash scripts/run_b_blogger_v15.sh      # v15
# v18：blogger LoRA，全量 Bridge，删发呆帧
# v20：
bash scripts/run_b_v20.sh
```

## 仓库里有什么

| 放入 Git | 不要放入 Git |
| --- | --- |
| 脚本、配置、数据清单、训练 jsonl | `models/`（7B 权重） |
| v3 / v4 / v5 / v6 的轻量 adapter | `data/`（Bridge 分片） |
| `final_results/` 的表和视频 | v15 / v18 / v20 的 674MB `adapter_model.safetensors` |

v20 权重用 GitHub Release 提供，见 `checkpoint_link.txt`。

## 实验要点

- **模型。** OpenVLA-7B 已在含 Bridge 的 OXE 上训练。BridgeData V2 由 WidowX 250 采集。推理 `unnorm_key=bridge_orig`，贪心解码。
- **Final。** 从 v18 的 train-acc adapter 继续。LoRA rank 32、all-linear，有效 batch 16，学习率 5e-4，图像随机裁剪。数据为任务相关运动帧，另混入 1,464 帧此前在另一组种子上记录的仿真成功片段。按训练动作 token 准确率保存，step 2652。
- **评测。** SimplerEnv WidowX Visual Matching，5 Hz，最多 60 步，Lanczos 256。机械臂位姿：勺子 `[0.147, 0.028]`，茄子 `[0.127, 0.06]`。物体位姿由 `obj_init_options.episode_id` 决定。
- **观察。** 删发呆帧（v3 对 v4）、改动作头（v6 对 v5）、以及把成功轨迹写回训练集（v20 对 v18），是三条分得开的训练决策。even10 上 Final 两边都会做；v3 仍偏茄子，v6 仍偏勺子。
- **LoRA 宽度。** 同一套 v3 数据上把 LoRA 从 `q/v` r8（4.2M）换成 `all-linear` r32（111M），even10 平均分仍是 15。T2 从 2/10 到 3/10，成功布局从 0、12 换成小模型没做成的 6、16、18；勺子推动目标物的布局从 3 个变成 6 个。泛化体现在更难的茄子任务和失败形态，不是总分。详见 [`docs/实验报告.md`](docs/实验报告.md) 第 4.4、6.1 节。
- **连续 vs 离散。** 同一套 v5 放置数据上，离散 token 是 0/20，连续 8 步 chunk（只执行第 1 步）是勺 4 茄 1、平均 25。连续改善的是够近时怎么放，不是任意初始位。Final 仍交离散，因为后面数据与续训又涨了 30 分。详见报告第 4.2、6.2 节。
- **任务数据连续头。** 同一结构在 v17/v20 任务运动帧上训满 4000 步（`oft_task4000`）：train-acc / loss 平均 5，第 4000 步平均 15，都低于 v6 的 25。收窄数据并训更久没有超过放置数据上早停的那次。详见报告第 4.5、6.3 节。

四个代表视频在 `final_results/representative/`。
