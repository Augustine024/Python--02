# Python--02

本项目为Python程序设计的小项目2

本项目使用 scikit-learn 自带的 Iris 数据集，通过 Matplotlib 展示分类器的决策区域、类别概率和三维决策平面。任务 4 读取保存的模型参数，对比训练到不同阶段时决策区域的变化。

## 运行方法

在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python main.py --completed --out outputs_check
python replay_states.py
```

主程序将六张必做图保存到 `outputs_check/`。运行结束时输出 `Unfinished plotting calls: 0`，表示六次必做绘图调用均已执行。回放脚本输出各阶段的训练和验证准确率，并将三联图保存到同一目录。

## 任务与输出

| 任务 | 实现 | 结果 |
| --- | --- | --- |
| 1 · 二维分类器比较 | 在同一花瓣长度与花瓣宽度网格上比较逻辑回归和随机森林。决策区域的背景表示模型预测类别，散点表示样本的实际类别。每个类别的概率图均使用 0–1 色标。 | [逻辑回归决策区域](outputs_check/logistic_regions.png) · [随机森林决策区域](outputs_check/forest_regions.png) · [逻辑回归概率图](outputs_check/logistic_probabilities.png) · [随机森林概率图](outputs_check/forest_probabilities.png) |
| 2 · 三维决策边界 | 在萼片宽度、花瓣长度和花瓣宽度构成的空间中绘制二分类模型的决策平面。平面上的点满足 `P(virginica) = 0.5`。 | [三维决策平面](outputs_check/boundary_3d.png) |
| 3 · 三维概率分布 | 在相同三维空间中选取 1,815 个网格探测点，用固定的 0–1 色标显示模型预测为 virginica 的概率。 | [三维概率图](outputs_check/probability_3d.png) |
| 4 · 训练状态回放 | 读取第 0、15 和 300 轮的权重与偏置，分别计算同一二维网格的预测类别，比较三个阶段的决策区域。 | [训练状态回放](outputs_check/learning_replay.png) |

所有特征轴均以厘米为单位。课件原文见 [任务 1](task-sources/Task-1.pdf)、[任务 2](task-sources/Task-2.pdf)、[任务 3](task-sources/Task-3.pdf) 和 [任务 4](task-sources/Task-4.pdf)。

## 实验结果

任务 1 使用花瓣长度和花瓣宽度对三种鸢尾花分类。固定随机种子为 42，分层划分出 105 个训练样本和 45 个验证样本。标准化参数由训练样本估计，并用于训练、验证和网格预测。

| 分类器 | 验证集正确数 | 验证集准确率 |
| --- | ---: | ---: |
| 逻辑回归 | 41 / 45 | 91.1% |
| 随机森林 | 43 / 45 | 95.6% |

在这次划分中，随机森林多正确分类了两个验证样本。二维决策区域图中的散点包含全部 150 个样本。任务 2 和 3 使用全部 100 个 versicolor 和 virginica 样本拟合独立的三维逻辑回归模型，两张三维图展示该模型的决策几何。

任务 4 从已保存的参数计算三个阶段的预测区域，准确率来自训练历史。 [已保存的模型参数](data/learning_states.npz) · [训练历史](data/learning_history.csv)

| 训练轮次 | 训练准确率 | 验证准确率 |
| ---: | ---: | ---: |
| 0 | 26.7% | 26.7% |
| 15 | 70.5% | 68.9% |
| 300 | 97.1% | 91.1% |

## 代码入口

- 数据划分、模型拟合和任务 1–3 的输出入口。 [main.py](main.py)
- 四个必做绘图函数与训练回放的单帧绘图函数。 [tasks.py](tasks.py)
- 训练状态读取和三联图输出入口。 [replay_states.py](replay_states.py)

##overleaf链接
https://www.overleaf.com/project/6b0798d368ef0595bc43841a/share#0933b70f23445b795ddf497b44bc024176bafaf2d4517cda
