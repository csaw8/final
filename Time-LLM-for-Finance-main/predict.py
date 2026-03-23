import torch
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from models import TimeLLM
from utils.timefeatures import time_features

class StockPredictor:
    def __init__(self, model_id="AStock_Test", data_filename="000001.csv", checkpoint_root="./checkpoints/"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # --- 核心修复：根据你的截图，文件名是 checkpoint 而不是 checkpoint.pth ---
        setting = '{}_{}'.format(model_id, data_filename.replace('.csv', ''))
        self.checkpoint_path = os.path.join(checkpoint_root, setting, 'checkpoint')
        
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
            # 根据你的 TimeLLM.py 第 49 行，代码内部强制改成了 BERT，这里必须对齐
            llm_model = 'BERT' 
            llm_dim = 768
            llm_layers = 6
            # 确保这个路径下有你的 BERT 模型文件
            llm_export = '/home/whs/models/bert' 
            prompt_domain = 'Financial'
            content = 'Stock price prediction.'
            embed = 'timeF'
            freq = 'd'

        self.configs = Configs()
        self.scaler = StandardScaler()
        
        # 初始化模型 (Time-LLM 内部会去加载 BERT)
        print(f"正在初始化模型并加载权重: {self.checkpoint_path}")
        self.model = TimeLLM.Model(self.configs).to(self.device).to(torch.bfloat16)
        
        if os.path.exists(self.checkpoint_path):
            # 加载时必须 map_location 到当前设备
            state_dict = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print("✅ 权重加载成功！")
        else:
            raise FileNotFoundError(f"❌ 还是找不到权重！请检查路径: {os.path.abspath(self.checkpoint_path)}")
            
        self.model.eval()

    def do_predict(self, csv_path):
        df_raw = pd.read_csv(csv_path)
        data = df_raw[['close']].values
        self.scaler.fit(data)
        data_norm = self.scaler.transform(data)

        input_data = data_norm[-self.configs.seq_len:]
        batch_x = torch.FloatTensor(input_data).unsqueeze(0).to(torch.bfloat16).to(self.device)

        # 修复 DatetimeIndex 逻辑
        df_stamp = df_raw[['date']].iloc[-self.configs.seq_len:]
        dates = pd.DatetimeIndex(pd.to_datetime(df_stamp['date']).values)
        data_stamp = time_features(dates, freq=self.configs.freq)
        data_stamp = torch.FloatTensor(data_stamp.transpose(1, 0)).unsqueeze(0).to(torch.bfloat16).to(self.device)

        # 构造 Dummy 输入
        batch_y = torch.zeros((1, self.configs.label_len + self.configs.pred_len, 1)).to(torch.bfloat16).to(self.device)
        batch_y_mark = torch.zeros((1, self.configs.label_len + self.configs.pred_len, 3)).to(torch.bfloat16).to(self.device)

        with torch.no_grad():
            # 调用 forecast 逻辑
            outputs = self.model(batch_x, data_stamp, batch_y, batch_y_mark)
            # 转换类型以兼容 NumPy
            pred = outputs.detach().cpu().float().numpy().reshape(-1, 1)
            return self.scaler.inverse_transform(pred).flatten()

if __name__ == "__main__":
    predictor = StockPredictor()
    
    # 请确保数据路径正确
    csv_file = './dataset/stock/000001.csv'
    if os.path.exists(csv_file):
        results = predictor.do_predict(csv_file)
        print("\n📈 预测成功！未来10天价格预测：")
        for i, p in enumerate(results):
            print(f"第 {i+1} 天: {p:.2f}")
    else:
        print(f"❌ 找不到数据文件: {csv_file}")