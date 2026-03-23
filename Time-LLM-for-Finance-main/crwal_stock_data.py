import gradio as gr
import pandas as pd
import numpy as np
import baostock as bs
import torch
import os
import warnings
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import timedelta
from sklearn.preprocessing import StandardScaler
from transformers import pipeline

# ====== 导入你项目内部的模块 ======
# 请确保运行此脚本的目录下有 models/ 和 utils/ 文件夹
from models import TimeLLM
from utils.timefeatures import time_features

# ============ 全局与环境配置 ============
# 强制禁用代理，防止 BaoStock 连接被 VPN 阻断
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''
os.environ['all_proxy'] = ''
warnings.filterwarnings('ignore')

matplotlib.use('Agg')
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.unicode_minus': False,
    'figure.autolayout': True 
})

# ============ 1. 数据获取模块 (BaoStock) ============
class AStockDataFetcher:
    def __init__(self):
        lg = bs.login()
        if lg.error_code != '0':
            print(f"❌ BaoStock 登录失败: {lg.error_msg}")
        else:
            print("✅ BaoStock 数据源就绪")

    def get_stock_daily(self, stock_code, start_date):
        try:
            code = f"sh.{stock_code}" if stock_code.startswith('6') else f"sz.{stock_code}"
            f_start = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}" if len(start_date)==8 else start_date
            
            rs = bs.query_history_k_data_plus(
                code, "date,open,high,low,close,volume",
                start_date=f_start, frequency="d", adjustflag="1"
            )
            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())
            if not data_list: return None
            
            df = pd.DataFrame(data_list, columns=["date", "open", "high", "low", "close", "volume"])
            df['date'] = pd.to_datetime(df['date'])
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            return df.sort_values('date').reset_index(drop=True)
        except Exception as e:
            print(f"数据获取错误: {e}")
            return None

    def __del__(self):
        try: bs.logout()
        except: pass

# ============ 2. 技术面：Time-LLM 预测引擎 ============
class StockPredictor:
    def __init__(self, model_id="AStock_Test", checkpoint_root="./checkpoints/"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_root = checkpoint_root
        self.model_id = model_id
        
        # 严格对齐你项目中的 TimeLLM.py 配置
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
            llm_export = '/home/whs/models/bert' # 【关键路径1】Time-LLM 底座
            prompt_domain = 'Financial'
            content = 'Stock price prediction.'
            freq = 'd'

        self.configs = Configs()
        self.scaler = StandardScaler()

    def do_predict(self, df_raw, stock_code, pred_days):
        # 动态更新预测天数
        self.configs.pred_len = pred_days
        
        setting = f"{self.model_id}_{stock_code}"
        ckpt_path = os.path.join(self.checkpoint_root, setting, 'checkpoint')
        
        if not os.path.exists(ckpt_path):
            print(f"⚠️ 找不到权重文件: {ckpt_path}")
            return None
            
        model = TimeLLM.Model(self.configs).to(self.device).to(torch.bfloat16)
        model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
        model.eval()
        
        data = df_raw[['close']].values
        self.scaler.fit(data)
        data_norm = self.scaler.transform(data)

        input_data = data_norm[-self.configs.seq_len:]
        batch_x = torch.FloatTensor(input_data).unsqueeze(0).to(torch.bfloat16).to(self.device)

        df_stamp = df_raw[['date']].iloc[-self.configs.seq_len:]
        dates = pd.DatetimeIndex(pd.to_datetime(df_stamp['date']).values)
        data_stamp = time_features(dates, freq=self.configs.freq)
        data_stamp = torch.FloatTensor(data_stamp.transpose(1, 0)).unsqueeze(0).to(torch.bfloat16).to(self.device)

        batch_y = torch.zeros((1, self.configs.label_len + self.configs.pred_len, 1)).to(torch.bfloat16).to(self.device)
        batch_y_mark = torch.zeros((1, self.configs.label_len + self.configs.pred_len, 3)).to(torch.bfloat16).to(self.device)

        with torch.no_grad():
            outputs = model(batch_x, data_stamp, batch_y, batch_y_mark)
            pred = outputs.detach().cpu().float().numpy().reshape(-1, 1)
            return self.scaler.inverse_transform(pred).flatten()

# ============ 3. 事件面：BART-MNLI 语义引擎 ============
class LocalShockAgent:
    def __init__(self, model_path='/home/whs/models/bart-mnli'): # 【关键路径2】语义 Agent
        print(f"📦 正在加载语义引擎: {model_path}")
        try:
            self.classifier = pipeline(
                "zero-shot-classification", 
                model=model_path, 
                device=0 if torch.cuda.is_available() else -1,
                model_kwargs={"torch_dtype": torch.float16} # 节省一半显存
            )
            self.ready = True
            print("✅ 语义引擎加载成功")
        except Exception as e:
            print(f"⚠️ 语义引擎加载失败 (检查路径或显存): {e}")
            self.ready = False

    def get_multiplier(self, text):
        if not text or len(text.strip()) == 0 or not self.ready:
            return 1.0, "保持技术面原趋势 (无外部扰动)"
            
        labels = ["positive impact", "negative impact", "neutral"]
        res = self.classifier(text, candidate_labels=labels)
        scores = dict(zip(res['labels'], res['scores']))
        
        # 冲击系数计算公式
        multiplier = 1.0 + (scores['positive impact'] - scores['negative impact']) * 0.15
        multiplier = max(0.85, min(1.15, multiplier)) # 限制单次最大冲击波动为 15%
        
        status = f"{'利好' if multiplier > 1.02 else '利空' if multiplier < 0.98 else '中性'} (系数: {multiplier:.3f})"
        return multiplier, status

# ============ 4. 系统统筹与 Gradio 界面 ============
class FinancialPredictionSystem:
    def __init__(self):
        self.fetcher = AStockDataFetcher()
        self.predictor = StockPredictor()
        self.shock_agent = LocalShockAgent()
        self.stock_presets = {"平安银行": "000001", "贵州茅台": "600519", "招商银行": "600036", "中国平安": "601318"}

    def analyze_stock(self, stock_name, stock_code, start_date, pred_days, event_text):
        try:
            # 1. 抓取数据
            df = self.fetcher.get_stock_daily(stock_code, start_date)
            if df is None: return "## ❌ 无法从 BaoStock 获取数据，请检查网络或代码", None, ""

            # 2. 技术面预测 (Time-LLM)
            base_f = self.predictor.do_predict(df, stock_code, pred_days)
            if base_f is None: return f"## ⚠️ 找不到该股票的 Time-LLM 权重\n请确认 `./checkpoints/AStock_Test_{stock_code}/checkpoint` 存在", None, ""

            # 3. 消息面判定 (BART-MNLI)
            m_shock, shock_info = self.shock_agent.get_multiplier(event_text)
            
            # 4. 融合扰动 (应用衰减机制，远期回归技术面)
            final_f = []
            for i, p in enumerate(base_f):
                decay = max(0, (len(base_f) - i) / len(base_f))
                final_f.append(p * (1.0 + (m_shock - 1.0) * decay))
            
            # 5. 生成报告和图表
            ret = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
            report = f"""# 📈 {stock_name} ({stock_code}) 深度推演报告
- **注入事件**: {event_text if event_text else '无'}
- **语义研判**: {shock_info}
- **预测天数**: {len(base_f)} 天
- **区间历史收益率**: {ret:.2f}%
"""
            chart = self._generate_plot(df, base_f, final_f, stock_code)
            return report, chart, f"推理完成 | Time-LLM 预测 ✅ | BERT 语义评估 ✅"
        except Exception as e:
            import traceback
            return f"## ❌ 系统异常\n```python\n{traceback.format_exc()}\n```", None, ""

    def _generate_plot(self, df, base_f, final_f, code):
        fig, ax = plt.subplots(figsize=(11, 5))
        hist = df.tail(60) # 显示最近60天的历史数据作为对比背景
        ax.plot(hist['date'], hist['close'], label='Historical (60d)', color='#8c564b', alpha=0.7)
        
        last_d = hist['date'].iloc[-1]
        f_dates = [last_d + timedelta(days=i+1) for i in range(len(base_f))]
        
        # 连接点平滑处理（让预测曲线和历史曲线连在一起）
        base_plot = np.insert(base_f, 0, hist['close'].iloc[-1])
        final_plot = np.insert(np.array(final_f), 0, hist['close'].iloc[-1])
        plot_dates = [last_d] + f_dates

        # 画线
        ax.plot(plot_dates, base_plot, '--', label='Time-LLM (Tech Only)', color='#1f77b4', linewidth=1.5)
        ax.plot(plot_dates, final_plot, label='Time-LLM + NLP (Event Driven)', color='#d62728', linewidth=2.5)
        
        # 格式化
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        plt.xticks(rotation=30)
        ax.set_title(f"Counterfactual Inference: {code}", fontsize=14)
        ax.legend()
        ax.grid(True, linestyle=':', alpha=0.5)
        return fig

    def create_interface(self):
        with gr.Blocks(theme=gr.themes.Soft(), title="Time-LLM 金融系统") as demo:
            gr.Markdown("# 🚀 Time-LLM + BART-MNLI 双模型金融决策系统")
            gr.Markdown("融合 Time-LLM 技术面特征提取与 NLP 事件驱动的“反事实量化推演”。")
            
            with gr.Row():
                with gr.Column(scale=1):
                    name = gr.Dropdown(list(self.stock_presets.keys()), label="自选股", value="平安银行")
                    code = gr.Textbox(label="代码", value="000001")
                    date = gr.Textbox(label="历史起点 (YYYYMMDD)", value="20240101")
                    
                    # 显式定义滑块，防止 Gradio 渲染 BUG
                    pred_days = gr.Slider(5, 30, 10, label="预测天数", step=1) 
                    
                    event = gr.Textbox(label="⚡ 扰动注入 (输入假设突发事件)", placeholder="如：央行宣布大幅降息...", lines=3)
                    
                    # 显式定义按钮
                    btn = gr.Button("开始双模型推演", variant="primary")
                    
                with gr.Column(scale=2):
                    out_r = gr.Markdown(label="分析报告")
                    out_c = gr.Plot(label="推演走势")
                    out_i = gr.Markdown()
            
            # 联动：切换股票名称时自动填入代码
            name.change(lambda x: self.stock_presets.get(x, ""), inputs=name, outputs=code)
            
            # 核心点击事件绑定
            btn.click(
                fn=self.analyze_stock, 
                inputs=[name, code, date, pred_days, event], 
                outputs=[out_r, out_c, out_i]
            )
        return demo

if __name__ == "__main__":
    print("⏳ 正在初始化双模型系统（可能需要几十秒加载模型），请稍候...")
    app = FinancialPredictionSystem()
    # 启动 Gradio 服务，share=False 提高本地响应速度
    app.create_interface().launch(server_name="0.0.0.0", server_port=7871, share=False)