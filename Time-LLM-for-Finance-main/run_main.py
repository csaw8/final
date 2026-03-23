import argparse
import torch
from accelerate import Accelerator
from torch import nn, optim
from tqdm import tqdm
import numpy as np
import os
import warnings

# 导入项目内部模块
from models import TimeLLM
from data_provider.data_factory import data_provider
from utils.tools import EarlyStopping, adjust_learning_rate, vali

warnings.filterwarnings('ignore')
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

def main():
    parser = argparse.ArgumentParser(description='Time-LLM for AStock (Path & Dtype Synced)')

    # ===================== 1. 基础任务配置 =====================
    parser.add_argument('--model_id', type=str, default='AStock_Test')
    parser.add_argument('--task_name', type=str, default='long_term_forecast')
    parser.add_argument('--data', type=str, default='AStock')
    parser.add_argument('--root_path', type=str, default='./dataset/stock/')
    parser.add_argument('--data_path', type=str, default='000001.csv')
    parser.add_argument('--features', type=str, default='S')
    parser.add_argument('--target', type=str, default='close')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')
    parser.add_argument('--stock_codes', type=str, nargs='+', default=['000001', '600519', '600036', '601318'], 
                        help='List of stock codes to train')

    # ===================== 2. 模型结构参数 (严格对齐) =====================
    parser.add_argument('--seq_len', type=int, default=64) 
    parser.add_argument('--label_len', type=int, default=32)
    parser.add_argument('--pred_len', type=int, default=60)
    parser.add_argument('--d_model', type=int, default=16)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--d_ff', type=int, default=128)
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--enc_in', type=int, default=1)
    parser.add_argument('--dec_out', type=int, default=1)
    parser.add_argument('--c_out', type=int, default=1)

    # ===================== 3. LLM 配置 (补全) =====================
    parser.add_argument('--llm_model', type=str, default='GPT2')
    parser.add_argument('--llm_dim', type=int, default=768)
    parser.add_argument('--llm_layers', type=int, default=6)
    parser.add_argument('--llm_export', type=str, default='checkpoints/gpt2')
    parser.add_argument('--prompt_domain', type=str, default='Financial')
    parser.add_argument('--content', type=str, default='Stock price prediction.')
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--freq', type=str, default='d')

    # ===================== 4. 训练超参数 =====================
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=8) 
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--lradj', type=str, default='type1')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--use_amp', action='store_true', default=False, help='Use automatic mixed precision')
    parser.add_argument('--output_attention', action='store_true', default=False, help='Output attention')

    args = parser.parse_args()
    accelerator = Accelerator()

    # 遍历所有股票代码进行训练
    for stock_code in args.stock_codes:
        accelerator.print(f"\n=== 开始训练股票: {stock_code} ===")
        
        # 更新数据路径
        args.data_path = f"{stock_code}.csv"
        
        # 数据准备
        try:
            train_data, train_loader = data_provider(args, flag='train')
            vali_data, vali_loader = data_provider(args, flag='val')
            test_data, test_loader = data_provider(args, flag='test')
        except Exception as e:
            accelerator.print(f"❌ 股票 {stock_code} 数据加载失败: {e}")
            continue

        # 模型初始化与类型转换 (强制 bfloat16)
        model = TimeLLM.Model(args).to(accelerator.device).to(torch.bfloat16)
        
        model_optim = optim.Adam(model.parameters(), lr=args.learning_rate)
        criterion = nn.MSELoss()
        mae_metric = nn.L1Loss()

        model, model_optim, train_loader, vali_loader, test_loader = accelerator.prepare(
            model, model_optim, train_loader, vali_loader, test_loader
        )

        # ===================== 路径统一化修改 =====================
        # 生成如: AStock_Test_000001 的目录名
        setting = '{}_{}'.format(args.model_id, stock_code)
        path = os.path.join(args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        early_stopping = EarlyStopping(patience=args.patience, verbose=True)

        # 训练循环
        for epoch in range(args.train_epochs):
            model.train()
            train_loss = []
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(train_loader)):
                model_optim.zero_grad()
                
                # 类型对齐
                batch_x = batch_x.to(torch.bfloat16).to(accelerator.device)
                batch_y = batch_y.to(torch.bfloat16).to(accelerator.device)
                batch_x_mark = batch_x_mark.to(torch.bfloat16).to(accelerator.device)
                batch_y_mark = batch_y_mark.to(torch.bfloat16).to(accelerator.device)

                outputs = model(batch_x, batch_x_mark, batch_y, batch_y_mark)
                
                f_dim = -1 if args.features == 'MS' else 0
                outputs = outputs[:, -args.pred_len:, f_dim:]
                batch_y = batch_y[:, -args.pred_len:, f_dim:]
                
                loss = criterion(outputs.to(torch.float32), batch_y.to(torch.float32))
                
                train_loss.append(loss.item())
                accelerator.backward(loss)
                model_optim.step()

            train_loss = np.average(train_loss)
            vali_loss, _ = vali(args, accelerator, model, vali_data, vali_loader, criterion, mae_metric)
            
            accelerator.print(f"股票 {stock_code} | Epoch: {epoch+1} | Train Loss: {train_loss:.6f} Vali Loss: {vali_loss:.6f}")
            
            # 这里的 EarlyStopping 会将 checkpoint.pth 存入 path
            early_stopping(vali_loss, model, path)
            if early_stopping.early_stop:
                break
            adjust_learning_rate(accelerator, model_optim, None, epoch + 1, args)

        accelerator.print(f"✅ 股票 {stock_code} 训练成功！权重保存在: {os.path.join(path, 'checkpoint.pth')}")

    accelerator.print("\n=== 所有股票训练完成 ===")

if __name__ == '__main__':
    main()