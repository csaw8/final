# A股金融数据获取模块
# 使用akshare获取A股历史数据

import akshare as ak
import pandas as pd
import os
from datetime import datetime, timedelta

class AStockDataFetcher:
    """A股数据获取器"""
    
    def __init__(self, data_dir="./dataset/stock/"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    def get_stock_daily(self, symbol="000001", start_date="20230101", end_date=None):
        """
        获取个股日线数据
        
        Parameters:
        -----------
        symbol : str
            股票代码，如 "000001"（平安银行）、"600519"（贵州茅台）
        start_date : str
            开始日期，格式 "YYYYMMDD"
        end_date : str
            结束日期，格式 "YYYYMMDD"，默认为今天
        
        Returns:
        --------
        pd.DataFrame
            包含日期、开盘、收盘、最高、最低、成交量等
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")
        
        try:
            # akshare的股票日线接口
            df = ak.stock_zh_a_hist(
                symbol=symbol, 
                period="daily", 
                start_date=start_date, 
                end_date=end_date,
                adjust="qfq"  # 前复权
            )
            
            # 重命名列为英文
            df = df.rename(columns={
                '日期': 'date',
                '股票代码': 'symbol',
                '开盘': 'open',
                '收盘': 'close',
                '最高': 'high',
                '最低': 'low',
                '成交量': 'volume',
                '成交额': 'amount',
                '振幅': 'amplitude',
                '涨跌幅': 'change_pct',
                '涨跌额': 'change',
                '换手率': 'turnover'
            })
            
            # 添加股票代码列
            df['symbol'] = symbol
            
            return df
            
        except Exception as e:
            print(f"获取股票 {symbol} 数据失败: {e}")
            return None
    
    def get_index_daily(self, index_code="sh000001"):
        """
        获取指数日线数据
        
        Parameters:
        -----------
        index_code : str
            指数代码，如 "sh000001"（上证指数）、"sz399001"（深证成指）
        
        Returns:
        --------
        pd.DataFrame
        """
        try:
            if index_code.startswith("sh"):
                df = ak.stock_zh_index_daily(symbol=index_code)
            else:
                df = ak.stock_zh_index_daily(symbol=index_code)
            
            df = df.rename(columns={
                'date': 'date',
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'volume': 'volume'
            })
            
            return df
            
        except Exception as e:
            print(f"获取指数 {index_code} 数据失败: {e}")
            return None
    
    def get_multiple_stocks(self, symbols, start_date="20230101", end_date=None):
        """
        批量获取多只股票数据
        
        Parameters:
        -----------
        symbols : list
            股票代码列表，如 ["000001", "600519", "300750"]
        
        Returns:
        --------
        dict
            {股票代码: DataFrame}
        """
        all_data = {}
        
        for symbol in symbols:
            print(f"正在获取 {symbol} ...")
            df = self.get_stock_daily(symbol, start_date, end_date)
            if df is not None:
                all_data[symbol] = df
                # 保存到文件
                df.to_csv(f"{self.data_dir}{symbol}.csv", index=False)
                print(f"  ✓ {symbol} 获取成功，共 {len(df)} 条数据")
            else:
                print(f"  ✗ {symbol} 获取失败")
        
        return all_data
    
    def get_stock_info(self, symbol="000001"):
        """
        获取股票基本信息
        """
        try:
            df = ak.stock_individual_info_em(symbol=symbol)
            return df
        except Exception as e:
            print(f"获取股票 {symbol} 基本信息失败: {e}")
            return None


def demo():
    """演示用法"""
    fetcher = AStockDataFetcher()
    
    # 获取单只股票
    print("="*50)
    print("获取平安银行(000001)日线数据...")
    df = fetcher.get_stock_daily("000001", "20240101")
    if df is not None:
        print(df.head())
        print(f"数据范围: {df['date'].min()} 至 {df['date'].max()}")
    
    print("\n" + "="*50)
    print("获取上证指数日线数据...")
    df_index = fetcher.get_index_daily("sh000001")
    if df_index is not None:
        print(df_index.head())
    
    print("\n" + "="*50)
    print("批量获取多只股票...")
    # 获取A股常用股票
    stocks = ["000001", "600519", "600036", "601318", "300750"]
    all_data = fetcher.get_multiple_stocks(stocks, "20240101")
    print(f"成功获取 {len(all_data)} 只股票数据")


if __name__ == "__main__":
    demo()
