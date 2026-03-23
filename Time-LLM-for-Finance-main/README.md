# 基于Time-LLM 的股票预测系统

基于 Time-LLM 模型的 A 股价格预测与风险分析系统，支持多股票训练、可视化预测和风险指标计算。

current version is based on Time-LLM

Co-developed by **You Yunye, Wang Hansen and Huang Tianhao**

this work is an entry for the 44th "Challenge Cup" Competition of Tsinghua University.

## 项目概述

本项目利用 Time-LLM（Time-series Long-term Forecasting with Large Language Models）模型，结合 BERT 预训练语言模型，实现对 A 股股票价格的长期预测。系统提供 Web 可视化界面，支持多股票选择、自定义预测周期和风险偏好设置。

## 核心功能

- **多股票支持**：可以支持平安银行、贵州茅台、招商银行、中国平安等多支股票
- **长期预测**：支持 5-60 天的股票价格预测
- **风险分析**：自动计算总收益率、年化收益率、年化波动率、夏普比率、最大回撤等指标
- **可视化界面**：基于 Gradio 的 Web 界面，直观展示历史数据和预测结果
- **数据获取**：通过 akshare 实时获取 A 股历史数据

## 项目结构

```
├── app.py                  # 主应用程序，Gradio Web 界面
├── model_infer.py          # 模型推理模块，包含 TimeLLMStockInfer 类
├── run_main.py            # 模型训练脚本，支持多股票批量训练
├── predict.py             # 预测脚本（独立版本）
├── crwal_stock_data.py    # 股票数据爬取脚本
├── models/                # 模型定义目录
│   └── TimeLLM.py        # Time-LLM 模型实现
├── data_provider/         # 数据提供器目录
├── dataset/              # 数据集目录
├── checkpoints/          # 模型权重保存目录
├── utils/                # 工具函数目录
├── layers/               # 神经网络层定义
├── requirements.txt      # 依赖包列表
└── README.md            # 项目说明文档
```

## 核心模块说明

### 1. app.py - Web 可视化界面
- **AStockDataFetcher**：股票数据获取类，支持日期范围检查
- **RiskMetrics**：风险指标计算类，包含多种金融指标
- **FinancialPredictionSystem**：主系统类，集成数据获取、模型推理和可视化

### 2. model_infer.py - 模型推理
- **TimeLLMStockInfer**：模型推理类
  - 支持 60 天长期预测
  - 内置缓存机制，相同数据直接返回缓存结果
  - 随机种子固定，确保预测结果可重复
  - 自动处理模型输出长度不足的情况

### 3. run_main.py - 模型训练
- 支持多股票批量训练
- 使用 Accelerate 进行分布式训练加速
- 自动保存模型权重到 checkpoints 目录
- 支持早停机制（Early Stopping）

### 4. crwal_stock_data.py - 数据爬取
- 爬取 A 股历史数据（后复权）
- 支持多股票批量爬取
- 自动保存为 CSV 格式到 dataset 目录

### 5. models/TimeLLM.py - 模型定义
- **FlattenHead**：输出层，包含 Dropout 和线性变换
- **Model**：Time-LLM 主模型
  - 集成 BERT 预训练模型
  - 支持时间序列特征提取
  - 包含 Reprogramming Layer 进行时间序列重编程

## 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖包：
- torch==2.10.0
- transformers
- accelerate
- gradio==6.9.0
- akshare==1.18.37
- pandas==3.0.1
- numpy==2.4.3
- matplotlib==3.10.8
- scikit-learn==1.8.0

## 使用说明

### 1. 数据准备

首先爬取股票历史数据：

```bash
python crwal_stock_data.py
```

### 2. 模型训练

训练多股票模型：

```bash
python run_main.py
```

默认训练以下股票：
- 000001（平安银行）
- 600519（贵州茅台）
- 600036（招商银行）
- 601318（中国平安）

训练好的模型权重将保存在 `checkpoints/AStock_Test_{股票代码}/` 目录下。

### 3. 启动 Web 界面

```bash
python app.py
```

启动后访问 `http://localhost:7870` 即可使用可视化界面。

### 4. 使用界面

1. **选择股票**：从下拉菜单选择要分析的股票
2. **设置开始日期**：输入分析的起始日期（格式：YYYYMMDD）
3. **设置预测天数**：拖动滑块选择 5-60 天的预测周期
5. **点击"开始分析"**：查看分析报告和预测图表

## 模型配置

### Time-LLM 模型参数

```python
seq_len = 64          # 输入序列长度
label_len = 32        # 标签长度
pred_len = 60         # 预测长度（天数）
d_model = 16          # 模型维度
n_heads = 8           # 注意力头数
d_ff = 128            # 前馈网络维度
patch_len = 16        # Patch 长度
stride = 8            # Patch 步长
dropout = 0.1         # Dropout 比率
llm_model = 'BERT'    # 使用 BERT 作为基础模型
llm_dim = 768         # BERT 模型维度
```

## 注意事项

1. **模型权重路径**：确保 `checkpoints/` 目录下有对应股票的模型权重
2. **BERT 模型路径**：在 `model_infer.py` 中设置正确的 BERT 模型路径
3. **数据范围**：开始日期不能早于 2000-01-01，不能晚于当前日期
4. **数据量要求**：至少需要 10 天的历史数据才能进行分析
5. **CUDA 支持**：建议使用 GPU 进行训练和推理，提升速度

## 风险指标说明

- **总收益率**：整个分析周期内的收益率
- **年化收益率**：按年化计算的收益率
- **年化波动率**：收益率的标准差，衡量风险
- **夏普比率**：风险调整后的收益率，数值越高越好
- **最大回撤**：从峰值到谷底的最大跌幅

## 致谢

- Time-LLM 模型：https://github.com/KimMeen/Time-LLM
- BERT 预训练模型：Google
- akshare 数据接口：https://www.akshare.xyz/
