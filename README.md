# 家庭电力消耗多变量时间序列预测

本仓库是“2026年专硕机器学习课程项目”的完整代码与实验结果。任务是使用过去90天的多变量家庭用电数据，分别预测未来90天和365天的每日 `Global_active_power`。

公开仓库地址：<https://github.com/hjj0610/household-power-forecasting>

最终比较三种方法：

1. LSTM；
2. Transformer；
3. 本项目提出的 CAFE-Fusion（Calendar-Aware Feature Expansion Fusion）。

CAFE-Fusion 将 LSTM 近期动态路径与“多尺度历史摘要 + 已知未来日历 + Ridge”的可外推路径融合。无数据泄漏实验中，365天任务相较最优基础模型将 MSE 降低17.87%、MAE 降低11.05%，同时显著降低随机种子方差。

## 仓库结构

```text
.
├── README.md
├── requirements.txt
├── report/
│   ├── report.tex                 # XeLaTeX 实验报告
│   └── figures/                   # 报告引用图片
├── results/
│   ├── metrics_summary.csv        # 五轮均值与标准差
│   ├── neural_metrics_detail.csv  # LSTM/Transformer 五轮明细
│   ├── fusion_metrics_detail.csv  # CAFE-Fusion 五轮明细
│   ├── data_summary.json
│   └── predictions/               # 代表性测试窗口预测值
└── src/
    ├── power_forecasting.py       # 数据处理、LSTM、Transformer
    ├── feature_engineering.py     # CAFE 多尺度与未来日历特征
    ├── cafe_fusion_forecasting.py # CAFE-Fusion 训练与评价
    └── plot_results.py            # 由结果 CSV 生成报告图片
```

## 数据下载

原始数据来自 UCI Individual Household Electric Power Consumption：

<https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption>

下载并解压后，将文件放在仓库根目录：

```text
household_power_consumption.txt
```

该文件约127MB，超过 GitHub 常规单文件限制，因此不包含在仓库中。

## 环境配置

建议使用 Python 3.10 或更高版本：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 数据处理与无泄漏划分

- 分钟级数据按日聚合；
- `Global_active_power`、`Global_reactive_power` 和三个 `Sub_metering` 按天求和；
- `Voltage`、`Global_intensity` 按天取平均；
- 每日有效分钟数少于1000的日期视为低质量日并进行时间插值；
- 构造 `Sub_metering_remainder` 和星期、月份、年内位置等周期特征；
- 输入窗口为90天，输出窗口分别为90天与365天。

本项目没有直接对滑动窗口做普通80/20切分，因为相邻窗口的输出区间会重叠。代码使用 purged chronological split：训练/验证目标必须严格早于测试目标，并在开发集与测试集之间隔离 `horizon - 1` 个窗口。

| 预测长度 | 训练窗口 | 验证窗口 | 隔离窗口 | 测试窗口 |
|---:|---:|---:|---:|---:|
| 90天 | 782 | 138 | 89 | 253 |
| 365天 | 362 | 63 | 364 | 198 |

验证集用于选择 epoch、Ridge 正则系数和融合权重。最终模型使用选定超参数在 `train + validation` 上从头训练，测试集不参与调参。

## 运行 LSTM 与 Transformer

```bash
python src/power_forecasting.py \
  --models lstm transformer \
  --horizons 90 365 \
  --seeds 2026 2027 2028 2029 2030 \
  --epochs 45 \
  --patience 9 \
  --refit-trainval \
  --device cpu \
  --output-dir outputs_neural
```

## 运行 CAFE-Fusion

```bash
python src/cafe_fusion_forecasting.py \
  --horizons 90 365 \
  --seeds 2026 2027 2028 2029 2030 \
  --output-dir outputs_fusion
```

## 生成结果图片

仓库已包含最终图片。如需由 `results/` 中的 CSV 重新生成：

```bash
python src/plot_results.py
```


## 最终结果

五轮随机种子为 `2026, 2027, 2028, 2029, 2030`。以下均为无目标重叠划分下的测试结果：

| 预测长度 | 模型 | MSE 均值 | MSE std | MAE 均值 | MAE std |
|---:|---|---:|---:|---:|---:|
| 90 | LSTM | 119623.55 | 1611.85 | 262.54 | 2.42 |
| 90 | Transformer | 127559.32 | 2380.52 | 271.51 | 3.81 |
| 90 | CAFE-Fusion | 119671.71 | 1488.73 | 263.23 | 2.41 |
| 365 | LSTM | 158334.52 | 9544.92 | 310.01 | 11.02 |
| 365 | Transformer | 169675.31 | 19568.63 | 319.80 | 19.39 |
| 365 | CAFE-Fusion | **130045.76** | **398.09** | **275.77** | **0.96** |

90天任务中，CAFE-Fusion 与 LSTM 的 MSE 仅相差0.04%，但方差更低；365天任务中，CAFE-Fusion 的 MSE 和 MAE 分别降低17.87%与11.05%。
