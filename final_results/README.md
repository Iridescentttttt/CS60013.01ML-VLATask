# even10 短名单汇总

评测协议：`config/eval_states_vm_layouts_even10.json`。官方 Visual Matching 偶数 layout 去掉 2、4，留下 **0 6 8 10 12 14 16 18 20 22**。每任务 10 次，共 20 次。5 Hz，最长 60 步，Lanczos 256。

权重：v15 用 acc adapter，v18 / v20 用 train-acc adapter。v20 的视频从已有 even10 结果复制，未重跑。其余模型在 GPU 1 上新跑。

| 模型 | 勺子 | 茄子 | 合计 | 勺子成功 layout | 茄子成功 layout |
|---|---|---|---|---|---|
| base | 2/10 | 1/10 | 3/20 | 18 22 | 0 |
| v1 | 0/10 | 0/10 | 0/20 | — | — |
| v3 | 1/10 | 2/10 | 3/20 | 20 | 0 12 |
| v4 | 0/10 | 0/10 | 0/20 | — | — |
| v5 | 0/10 | 0/10 | 0/20 | — | — |
| v6 | 4/10 | 1/10 | 5/20 | 16 18 20 22 | 18 |
| v15_acc | 0/10 | 0/10 | 0/20 | — | — |
| v18_trainacc | 1/10 | 1/10 | 2/20 | 18 | 8 |
| v20_trainacc | 7/10 | 4/10 | 11/20 | 6 12 14 16 18 20 22 | 0 10 18 22 |
| ecot_base | 3/10 | 0/10 | 3/20 | 6 8 20 | — |
| ecot_lora | 0/10 | 0/10 | 0/20 | — | — |

OpenVLA 提交的 Final 仍是 v20 trainacc。`ecot_base` / `ecot_lora` 是另一条 Embodied-CoT 对照，共用 even10，不参与 OpenVLA 的 checkpoint 选择。

`ecot_lora` 的 T1 layout 12、14、16、20 因推理服务 HTTP 500 中断（分别跑了 24、26、4、58 步）；其余 16 次跑满 60 步后失败。20 次均未成功。

每个模型目录里有 `summary.json`、`episodes.csv` 和 20 段 mp4。总表：`summary.csv`。
