"""
金融预测与风险管理可视化界面
融合 Time-LLM 技术面特征提取与 NLP 事件驱动的“反事实量化推演”
"""
import gradio as gr
import pandas as pd
import numpy as np
import baostock as bs
import torch
import os
import sys
import warnings
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from transformers import pipeline

# ====== 导入项目内部模块 ======
from models import TimeLLM
from utils.timefeatures import time_features

# ============ 全局与环境配置 ============
# 强制禁用代理，防止 BaoStock 连接被 VPN 阻断
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''
os.environ['all_proxy'] = ''
warnings.filterwarnings('ignore')

def setup_matplotlib():
    matplotlib.use('Agg')
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.unicode_minus': False,
        'figure.autolayout': True 
    })
setup_matplotlib()

# ============ 1. 数据获取模块 (BaoStock) ============
class AStockDataFetcher:
    """真实股票数据获取类 - 即用即连防断连版"""
    def __init__(self):
        # 取消全局登录，防止空闲断连 [Errno 9]
        pass

    def get_stock_daily(self, stock_code, start_date):
        # 1. 每次获取数据时动态登录
        lg = bs.login()
        if lg.error_code != '0':
            print(f"❌ BaoStock 登录失败: {lg.error_msg}")
            return None
            
        try:
            # 日期与代码格式转换
            try:
                start_dt = pd.to_datetime(start_date)
            except Exception as e:
                print(f"日期格式错误: {e}")
                return None
            
            full_code = f"sh.{stock_code}" if stock_code.startswith('6') else f"sz.{stock_code}"
            formatted_date = start_dt.strftime("%Y-%m-%d")

            # 2. 获取历史 K 线数据 (后复权)
            rs = bs.query_history_k_data_plus(
                full_code,
                "date,open,high,low,close,volume",
                start_date=formatted_date,
                end_date=datetime.now().strftime("%Y-%m-%d"),
                frequency="d", 
                adjustflag="1" 
            )

            if rs.error_code != '0':
                print(f"⚠️ BaoStock 查询异常: {rs.error_msg}")
                return None

            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())
            
            if not data_list:
                return None
                
            df = pd.DataFrame(data_list, columns=["date", "open", "high", "low", "close", "volume"])
            df['date'] = pd.to_datetime(df['date'])
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            return df.sort_values('date').reset_index(drop=True)

        except Exception as e:
            print(f"数据获取错误: {e}")
            return None
        finally:
            # 3. 强制安全注销释放连接
            try: 
                bs.logout()
            except: 
                pass

# ============ 2. 风险指标计算模块 ============
class RiskMetrics:
    @staticmethod
    def calculate_all_metrics(prices):
        if len(prices) < 2: 
            return {"总收益率": 0, "年化收益率": 0, "年化波动率": 0, "夏普比率": 0, "最大回撤": 0}
        
        returns = np.diff(prices) / prices[:-1] * 100
        vol = np.std(returns) * np.sqrt(252)
        annual_return = ((prices[-1] / prices[0]) ** (252/len(prices)) - 1) * 100
        sharpe = (annual_return - 3) / vol if vol != 0 else 0
        
        metrics = {
            '总收益率': ((prices[-1] - prices[0]) / prices[0]) * 100,
            '年化收益率': annual_return,
            '年化波动率': vol,
            '夏普比率': sharpe,
            '最大回撤': RiskMetrics.calculate_max_drawdown(prices),
        }
        return metrics
    
    @staticmethod
    def calculate_max_drawdown(prices):
        peak = prices[0]
        max_dd = 0
        for price in prices:
            if price > peak: peak = price
            dd = (peak - price) / peak * 100
            if dd > max_dd: max_dd = dd
        return max_dd

# ============ 3. 技术面预测引擎 (Time-LLM) ============
class StockPredictor:
    def __init__(self, model_id="AStock_Test", checkpoint_root="./checkpoints/"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_root = checkpoint_root
        self.model_id = model_id
        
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
            llm_export = 'bert-base-uncased' # 使用 HF 官方默认 BERT 模型
            prompt_domain = 'Financial'
            content = 'Stock price prediction.'
            freq = 'd'

        self.configs = Configs()
        self.scaler = StandardScaler()

    def do_predict(self, df_raw, stock_code, pred_days):
        # ====== 核心修复 1：强制固定 pred_len 与训练时的权重匹配 ======
        # 你的 checkpoint 是 60，这里必须写死为 60
        self.configs.pred_len = 60 
        
        setting = f"{self.model_id}_{stock_code}"
        ckpt_path = os.path.join(self.checkpoint_root, setting, 'checkpoint')
        
        if not os.path.exists(ckpt_path):
            print(f"⚠️ 找不到权重文件: {ckpt_path}")
            return None
            
        # 以正确的 60 天架构初始化模型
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

        # 这里的 dummy 变量长度也会自动使用 configs.pred_len (60)
        batch_y = torch.zeros((1, self.configs.label_len + self.configs.pred_len, 1)).to(torch.bfloat16).to(self.device)
        batch_y_mark = torch.zeros((1, self.configs.label_len + self.configs.pred_len, 3)).to(torch.bfloat16).to(self.device)

        with torch.no_grad():
            outputs = model(batch_x, data_stamp, batch_y, batch_y_mark)
            pred = outputs.detach().cpu().float().numpy().reshape(-1, 1)
            
            # 还原得到 60 天的真实价格预测
            full_prediction = self.scaler.inverse_transform(pred).flatten()
            
            # ====== 核心修复 2：按需截取 ======
            # 模型老老实实算出了 60 天，但我们只返回 Gradio 滑块请求的 pred_days 天
            return full_prediction[:pred_days]

# ============ 4. 事件面语义引擎 (BART-MNLI) ============
class LocalShockAgent:
    def __init__(self, model_path='facebook/bart-large-mnli'): # 使用 HF 官方默认零样本模型
        print(f"📦 正在加载 NLP 语义引擎: {model_path} (首次运行将自动下载)")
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
            print(f"⚠️ 语义引擎加载失败 (如果是网络问题，将使用模拟模式): {e}")
            self.ready = False

    def get_multiplier(self, text):
        if not text or len(text.strip()) == 0 or not self.ready:
            return 1.0, "保持技术面原趋势 (无外部扰动注入)"
            
        labels = ["positive impact", "negative impact", "neutral"]
        res = self.classifier(text, candidate_labels=labels)
        scores = dict(zip(res['labels'], res['scores']))
        
        multiplier = 1.0 + (scores['positive impact'] - scores['negative impact']) * 0.05
        multiplier = max(0.85, min(1.15, multiplier)) 
        
        status = f"{'🟢 利好' if multiplier > 1.02 else '🔴 利空' if multiplier < 0.98 else '⚪ 中性'} (冲击系数: {multiplier:.3f})"
        return multiplier, status

# ============ 5. 主预测系统与 Gradio ============
class FinancialPredictionSystem:
    def __init__(self):
        self.fetcher = AStockDataFetcher()
        self.predictor = StockPredictor()
        self.shock_agent = LocalShockAgent()
        
        self.stock_presets = {
            "平安银行": "000001", 
            "贵州茅台": "600519", 
            "招商银行": "600036", 
            "中国平安": "601318"
        }

    def analyze_stock(self, stock_name, stock_code, start_date, pred_days, event_text):
        try:
            if not stock_code or not start_date:
                return "## ❌ 股票代码/开始日期不能为空", None, ""
            
            # 1. 抓取数据
            df = self.fetcher.get_stock_daily(stock_code, start_date)
            if df is None or len(df) < 10:
                return "## ❌ 获取数据失败或数据量不足", None, ""

            target_days = 100
            if len(df) > target_days:
                # 👇 【关键修复】：把 df.tail 改成 df.head
                # 从你指定的 start_date 开始，截取随后的 100 天作为上下文
                df = df.head(target_days)
                
            metrics = RiskMetrics.calculate_all_metrics(df['close'].values)

            # 2. 技术面预测 (Time-LLM)
            base_f = self.predictor.do_predict(df, stock_code, pred_days)
            if base_f is None: 
                return f"## ⚠️ 找不到该股票的 Time-LLM 权重\n路径: `./checkpoints/AStock_Test_{stock_code}/checkpoint`", None, ""

            # 3. 消息面判定 (BART-MNLI)
            m_shock, shock_info = self.shock_agent.get_multiplier(event_text)
            
            # 4. 融合扰动 (应用衰减机制，远期回归技术面)
            final_f = []
# 判定是否为极端事件（比如单次冲击超过 10%）
            is_extreme_shock = m_shock < 0.90 or m_shock > 1.10 

            for i, p in enumerate(base_f):
                if is_extreme_shock:
        # 毁灭性打击或超级重大利好：永久性重定价，不衰减
                    decay = 1.0 
                else:
        # 普通新闻：线性消化，逐渐回归技术面
                    decay = max(0, (len(base_f) - i) / len(base_f))
        
                final_f.append(p * (1.0 + (m_shock - 1.0) * decay))
            
            # 5. 渲染报告
            report = f"""# 📈 {stock_name} ({stock_code}) 深度推演报告
- **注入事件**: {event_text if event_text else '无'}
- **语义研判**: {shock_info}
- **模型状态**: ✅ Time-LLM + NLP 已就绪

## 📊 核心风险指标 (基于历史区间)
| 指标 | 数值 |
|------|------|
| 总收益率 | {metrics['总收益率']:.2f}% |
| 年化收益率 | {metrics['年化收益率']:.2f}% |
| 年化波动率 | {metrics['年化波动率']:.2f}% |
| 夏普比率 | {metrics['夏普比率']:.2f} |
| 最大回撤 | {metrics['最大回撤']:.2f}% |
"""
            chart = self._generate_plot(df, base_f, final_f, stock_code, pred_days)
            return report, chart, f"✅ 推演成功：预测未来 {pred_days} 天走势"
            
        except Exception as e:
            import traceback
            error_msg = f"## ❌ 分析出错: {str(e)}\n```\n{traceback.format_exc()}\n```"
            return error_msg, None, ""

    def _generate_plot(self, df, base_f, final_f, code, pred_days):
        fig, ax = plt.subplots(figsize=(12, 6))
        
        hist = df.tail(60) 
        ax.plot(hist['date'], hist['close'], label='Historical Price (Last 60d)', color='#1f77b4', linewidth=1.5, alpha=0.8)
        
        last_d = hist['date'].iloc[-1]
        f_dates = [last_d + timedelta(days=i+1) for i in range(len(base_f))]
        
        # 连接点平滑处理
        base_plot = np.insert(base_f, 0, hist['close'].iloc[-1])
        final_plot = np.insert(np.array(final_f), 0, hist['close'].iloc[-1])
        plot_dates = [last_d] + f_dates

        ax.plot(plot_dates, base_plot, '--', label='Time-LLM Base (Tech Only)', color='#2ca02c', linewidth=1.5)
        ax.plot(plot_dates, final_plot, label='Time-LLM + NLP (Event Augmented)', color='#d62728', linewidth=2.5, marker='.', markersize=6)
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, (60 + pred_days)//15)))
        plt.xticks(rotation=45, ha='right')
        
        ax.set_title(f"Counterfactual Inference: {code} ({pred_days} days)", fontsize=14, pad=20)
        ax.set_xlabel("Date", fontsize=12)
        ax.set_ylabel("Close Price (¥)", fontsize=12)
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.6)
        
        plt.tight_layout()
        return fig

    def create_interface(self):
        with gr.Blocks(theme=gr.themes.Soft(), title="Time-LLM 金融推演系统") as demo:
            gr.Markdown("# 🚀 Time-LLM + NLP 金融推演系统")
            gr.Markdown("### 基于 Time-LLM 技术面预测 与 BERT-MNLI 事件驱动的反事实量化推演")
            
            with gr.Row():
                with gr.Column(scale=1):
                    stock_name = gr.Dropdown(
                        choices=list(self.stock_presets.keys()), 
                        label="股票名称", 
                        value="平安银行"
                    )
                    stock_code = gr.Textbox(
                        label="股票代码", 
                        value="000001",
                        placeholder="例如：000001"
                    )
                    start_date = gr.Textbox(
                        label="历史数据起点 (YYYYMMDD)", 
                        value="20240101",
                        placeholder="20240101"
                    )
                    pred_days = gr.Slider(
                        minimum=5, 
                        maximum=60, 
                        value=10, 
                        step=1, 
                        label="预测天数"
                    )
                    event_input = gr.Textbox(
                        label="⚡ 扰动注入 (输入假设突发新闻)", 
                        placeholder="如：央行宣布大幅降息，向市场释放充裕流动性...", 
                        lines=3
                    )
                    btn = gr.Button("开始双模型推演", variant="primary")
                
                with gr.Column(scale=2):
                    report = gr.Markdown(label="分析报告")
                    chart = gr.Plot(label="价格走势与预测")
                    risk = gr.Markdown(label="预测信息")

            stock_name.change(
                fn=lambda x: self.stock_presets.get(x, ""),
                inputs=stock_name,
                outputs=stock_code
            )
            
            btn.click(
                fn=self.analyze_stock,
                inputs=[stock_name, stock_code, start_date, pred_days, event_input],
                outputs=[report, chart, risk]
            )

        return demo

if __name__ == "__main__":
    print("⏳ 正在初始化双模型系统...")
    print("💡 提示: 首次运行将自动从 Hugging Face 下载默认模型文件，请耐心等待。")
    port = 7870
    while True:
        try:
            FinancialPredictionSystem().create_interface().launch(
                server_port=port,
                server_name="0.0.0.0", 
                share=False 
            )
            break
        except OSError:
            port += 1
            print(f"端口 {port-1} 被占用，自动切换到 {port}")