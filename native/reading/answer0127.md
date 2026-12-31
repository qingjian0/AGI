片段终点 [462] · SHA256 b82073e23d7607b27bcde9d80e698c64cb6e96198f2d9996f7a8c93cbfd4f36a

~~~~~~~~text
第 127 课已经实际运行。实验检验系统能否发现：现有 32 种规律解释不了一批观察，并在加入新规律结构后改善预测。

5 个随机种子、共 5,120 个测试任务中，新规律的**识别率约 89.0%**，已知规律的**误报率约 2.6%**。对于原规律库无法表达的任务，未见输入准确率从约 **53.5%** 提升到 **91.8%**。

这说明“发现现有解释不够用，再扩展候选结构”在这个小型任务中有效。限制也很明确：新结构 \(x_0x_3\) 由实验预先提供，系统还没有自己发明它，也没有训练神经网络。

- [native_cognition_127.py](sandbox:/workspace/scratch/afc638f8db44/native_cognition_127.py)
- [native_cognition_127_results.json](sandbox:/workspace/scratch/afc638f8db44/native_cognition_127_results.json)
~~~~~~~~

