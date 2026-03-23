import torch
import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from models import TimeLLM
from utils.timefeatures import time_features

class TimeLLMStockInfer:
    def __init__(self, model_ckpt_path='./checkpoints/AStock_Test_000001', pred_len=10):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pred_len = pred_len
        
        # 自动识别 checkpoint 或 checkpoint.pth
        self.checkpoint_path = os.path.join(model_ckpt_path, 'checkpoint')
        if not os.path.exists(self.checkpoint_path):
            self.checkpoint_path += '.pth'

        # 严格对齐训练时的 Configs
        class Configs:
            task_name = 'long_term_forecast'
            seq_len = 64
            label_len = 32
            pred_len = 10
            d_model = 16
            n_heads = 8
            d_ff = 128
            dropout = 0.1
            patch_len = 16
            stride = 8
            enc_in = 1
            dec_out = 1
            c_out = 1
            llm_model = 'BERT' 
            llm_dim = 768
            llm_layers = 6
            llm_export = '/home/whs/models/bert'
            prompt_domain = 'Financial'
            content = 'Stock price prediction.'
            embed = 'timeF'
            freq = 'd'

        self.configs = Configs()
        self.scaler = StandardScaler()
        
        # 添加缓存机制
        self.max_pred_len = 60  # 生成60天的预测数据
        self.cache = None
        self.cache_df_hash = None
        
        # 使用60天预测长度，与新训练的模型匹配
        self.configs.pred_len = 60
        
        # 初始化并加载模型
        self.model = TimeLLM.Model(self.configs).to(self.device).to(torch.bfloat16)
        if os.path.exists(self.checkpoint_path):
            print(f"✅ 加载模型权重: {self.checkpoint_path}")
            self.model.load_state_dict(torch.load(self.checkpoint_path, map_location=self.device))
            self.model.eval()
            # 确保所有Dropout层在评估模式下被禁用
            for m in self.model.modules():
                if isinstance(m, torch.nn.Dropout):
                    m.eval()
        else:
            raise FileNotFoundError(f"无法找到模型权重: {self.checkpoint_path}")

    def predict(self, df, pred_days=None):
        # 1. 数据预处理
        df = df[['date', 'close']].copy()
        data = df['close'].values.reshape(-1, 1)
        
        # 生成数据哈希值用于缓存
        df_hash = hash(tuple(data.flatten()))
        
        # 检查缓存是否有效
        if self.cache and self.cache_df_hash == df_hash:
            use_pred_len = pred_days if pred_days is not None else self.pred_len
            final_pred, future_dates = self.cache
            # 截取用户需要的预测长度
            final_pred = final_pred[:use_pred_len]
            future_dates = future_dates[:use_pred_len]
            return final_pred, future_dates
        
        # 设置随机种子，确保预测结果可重复
        torch.manual_seed(42)
        np.random.seed(42)
        
        # 缓存无效，重新生成预测
        self.scaler.fit(data)
        data_norm = self.scaler.transform(data)
        
        # 使用最大预测长度
        use_pred_len = self.max_pred_len
        
        # 2. 构造输入
        input_data = data_norm[-self.configs.seq_len:]
        batch_x = torch.FloatTensor(input_data).unsqueeze(0).to(torch.bfloat16).to(self.device)
        
        # 【修正 1】解决 'Series' object has no attribute 'dayofweek'
        # 显式构造 DatetimeIndex 以兼容新版 Pandas
        df_stamp = df[['date']].iloc[-self.configs.seq_len:]
        dates = pd.DatetimeIndex(pd.to_datetime(df_stamp['date']).values)
        data_stamp = time_features(dates, freq=self.configs.freq)
        data_stamp = torch.FloatTensor(data_stamp.transpose(1, 0)).unsqueeze(0).to(torch.bfloat16).to(self.device)

        # 3. 构造推理辅助变量
        # 动态获取时间特征维度
        mark_dim = data_stamp.shape[-1]
        batch_y = torch.zeros((1, self.configs.label_len + use_pred_len, 1)).to(torch.bfloat16).to(self.device)
        batch_y_mark = torch.zeros((1, self.configs.label_len + use_pred_len, mark_dim)).to(torch.bfloat16).to(self.device)

        # 4. 执行推理
        with torch.no_grad():
            # 确保模型在评估模式
            self.model.eval()
            # 【修正 2】处理模型返回的元组，解决解包错误 (expected 3, got 2)
            outputs = self.model(batch_x, data_stamp, batch_y, batch_y_mark)
            
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            # 转换 bfloat16 为 float32 以便 numpy 处理
            pred = outputs.detach().cpu().float().numpy().reshape(-1, 1)
            
            # 确保获取足够的预测长度
            if len(pred) < use_pred_len:
                # 如果模型输出不够长，使用最后一个值进行填充
                last_value = pred[-1] if len(pred) > 0 else data[-1]
                padding = np.full((use_pred_len - len(pred), 1), last_value)
                pred = np.vstack((pred, padding))
            
            # 截取最大预测长度并反归一化
            pred_res = pred[-use_pred_len:]
            final_pred = self.scaler.inverse_transform(pred_res).flatten()
            
            # 生成未来日期坐标
            last_date = pd.to_datetime(df['date'].iloc[-1])
            future_dates = [last_date + timedelta(days=i+1) for i in range(len(final_pred))]
            
            # 缓存结果
            self.cache = (final_pred, future_dates)
            self.cache_df_hash = df_hash
            
            # 根据用户请求截取
            if pred_days is not None:
                final_pred = final_pred[:pred_days]
                future_dates = future_dates[:pred_days]
            
            return final_pred, future_dates