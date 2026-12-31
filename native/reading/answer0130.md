片段终点 [823] · SHA256 94d4f94da2e3eb29653aa0b6fb8c766a2c5a7eabef7da38a9c52eb1e7595a409

~~~~~~~~text
## 第130课｜让模型根据成本决定是否修改知识

**已完成 CPU 神经网络训练与测试。** 使用 5 个随机种子，测试不同噪声、未知规律比例和扩展成本。

### 实测结果

| 决策方式 | 平均决策损失 ↓ |
|---|---:|
| 固定概率阈值 | 0.3406 |
| 成本感知决策 | **0.2897** |
| 固定误差阈值 | 0.3885 |

成本感知策略相对固定概率阈值降低约 **14.95%** 的平均损失。

### 模型学到了什么？

修改知识需要考虑两个因素

- 修改的成本有多大。
- 忽略新规律可能造成多大损失。

本实验采用的决策公式为

\[
\text{触发扩展}\iff P(\text{新规律}\mid D)\ge C
\]

这里将漏掉新规律的损失设为 1，\(C\) 为每次扩展的成本。

### 实验边界

模型实际训练了结构扩展决策网络。候选规律仍由程序生成，概率调整依赖已知的未知规律比例。结果尚未验证开放环境中的自主知识更新。

### 实验文件

- [native_cognition_130.py](sandbox:/workspace/scratch/afc638f8db44/native_cognition_130.py)
- [native_cognition_130_results.json](sandbox:/workspace/scratch/afc638f8db44/native_cognition_130_results.json)

源码依赖第129课的 [native_cognition_129.py](sandbox:/workspace/scratch/afc638f8db44/native_cognition_129.py)。

**第131课将研究持续学习中的知识保持**，验证模型连续接收新任务时，能否学习新规律并减少旧规律遗忘。
~~~~~~~~

