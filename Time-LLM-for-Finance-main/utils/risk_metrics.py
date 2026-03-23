"""
风险指标计算模块
计算各种金融风险指标
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

class RiskMetrics:
    """金融风险指标计算器"""
    
    @staticmethod
    def calculate_returns(prices: np.ndarray) -> np.ndarray:
        """计算收益率"""
        return np.diff(prices) / prices[:-1]
    
    @staticmethod
    def calculate_volatility(returns: np.ndarray, annualize: bool = True) -> float:
        """
        计算波动率
        
        Parameters:
        -----------
        returns : np.ndarray
            收益率序列
        annualize : bool
            是否年化
        
        Returns:
        --------
        float: 波动率
        """
        vol = np.std(returns)
        if annualize:
            # 假设一年252个交易日
            vol = vol * np.sqrt(252)
        return vol
    
    @staticmethod
    def calculate_var(returns: np.ndarray, confidence: float = 0.95) -> float:
        """
        计算VaR（Value at Risk）
        
        Parameters:
        -----------
        returns : np.ndarray
            收益率序列
        confidence : float
            置信度，如0.95表示95%置信水平
        
        Returns:
        --------
        float: VaR值
        """
        return np.percentile(returns, (1 - confidence) * 100)
    
    @staticmethod
    def calculate_cvar(returns: np.ndarray, confidence: float = 0.95) -> float:
        """
        计算CVaR（Conditional VaR）/ Expected Shortfall
        """
        var = RiskMetrics.calculate_var(returns, confidence)
        return np.mean(returns[returns <= var])
    
    @staticmethod
    def calculate_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.03) -> float:
        """
        计算夏普比率
        
        Parameters:
        -----------
        returns : np.ndarray
            收益率序列
        risk_free_rate : float
            无风险利率（年化）
        
        Returns:
        --------
        float: 夏普比率
        """
        # 年化收益率
        annual_return = np.mean(returns) * 252
        # 年化波动率
        annual_vol = np.std(returns) * np.sqrt(252)
        
        return (annual_return - risk_free_rate) / annual_vol
    
    @staticmethod
    def calculate_max_drawdown(prices: np.ndarray) -> Tuple[float, int, int]:
        """
        计算最大回撤
        
        Returns:
        --------
        (最大回撤, 峰值索引, 谷值索引)
        """
        # 计算累计最大值
        cummax = np.maximum.accumulate(prices)
        # 计算回撤
        drawdown = (prices - cummax) / cummax
        # 找到最大回撤
        max_dd = np.min(drawdown)
        max_dd_idx = np.argmin(drawdown)
        # 找到峰值
        peak_idx = np.argmax(prices[:max_dd_idx+1])
        
        return max_dd, peak_idx, max_dd_idx
    
    @staticmethod
    def calculate_sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.03) -> float:
        """
        计算索提诺比率（只考虑下行风险）
        """
        # 年化收益率
        annual_return = np.mean(returns) * 252
        
        # 下行波动率（只考虑负收益）
        negative_returns = returns[returns < 0]
        if len(negative_returns) == 0:
            return np.inf
        
        downside_vol = np.std(negative_returns) * np.sqrt(252)
        
        return (annual_return - risk_free_rate) / downside_vol
    
    @staticmethod
    def calculate_beta(returns: np.ndarray, market_returns: np.ndarray) -> float:
        """
        计算Beta系数
        """
        # 确保长度一致
        min_len = min(len(returns), len(market_returns))
        returns = returns[:min_len]
        market_returns = market_returns[:min_len]
        
        covariance = np.cov(returns, market_returns)[0, 1]
        market_variance = np.var(market_returns)
        
        return covariance / market_variance
    
    @staticmethod
    def calculate_calmar_ratio(returns: np.ndarray, prices: np.ndarray) -> float:
        """
        计算卡玛比率（收益/最大回撤）
        """
        # 年化收益率
        annual_return = np.mean(returns) * 252
        
        # 最大回撤
        max_dd, _, _ = RiskMetrics.calculate_max_drawdown(prices)
        
        if max_dd == 0:
            return np.inf
        
        return annual_return / abs(max_dd)
    
    @staticmethod
    def calculate_all_metrics(
        prices: np.ndarray, 
        market_returns: np.ndarray = None,
        risk_free_rate: float = 0.03
    ) -> Dict:
        """
        计算所有风险指标
        
        Parameters:
        -----------
        prices : np.ndarray
            价格序列
        market_returns : np.ndarray
            市场收益率序列（用于计算Beta）
        risk_free_rate : float
            无风险利率
        
        Returns:
        --------
        Dict: 所有风险指标
        """
        returns = RiskMetrics.calculate_returns(prices)
        
        metrics = {
            '总收益率': float((prices[-1] / prices[0] - 1) * 100),  # 百分比
            '年化收益率': float(np.mean(returns) * 252 * 100),
            '年化波动率': float(RiskMetrics.calculate_volatility(returns) * 100),
            '夏普比率': float(RiskMetrics.calculate_sharpe_ratio(returns, risk_free_rate)),
            '索提诺比率': float(RiskMetrics.calculate_sortino_ratio(returns, risk_free_rate)),
            'VaR(95%)': float(RiskMetrics.calculate_var(returns, 0.95) * 100),
            'CVaR(95%)': float(RiskMetrics.calculate_cvar(returns, 0.95) * 100),
        }
        
        # 最大回撤
        max_dd, peak_idx, dd_idx = RiskMetrics.calculate_max_drawdown(prices)
        metrics['最大回撤'] = float(max_dd * 100)
        
        # 卡玛比率
        metrics['卡玛比率'] = float(RiskMetrics.calculate_calmar_ratio(returns, prices))
        
        # Beta（如果有市场数据）
        if market_returns is not None:
            metrics['Beta'] = float(RiskMetrics.calculate_beta(returns, market_returns))
        
        return metrics
    
    @staticmethod
    def risk_level(score: float) -> str:
        """
        根据综合评分判断风险等级
        
        Parameters:
        -----------
        score : float
            综合评分（0-100）
        
        Returns:
        --------
        str: 风险等级
        """
        if score >= 80:
            return "🟢 低风险"
        elif score >= 60:
            return "🟡 中低风险"
        elif score >= 40:
            return "🟠 中等风险"
        elif score >= 20:
            return "🔴 中高风险"
        else:
            return "⛔ 高风险"
    
    @staticmethod
    def calculate_risk_score(metrics: Dict) -> float:
        """
        计算综合风险评分（0-100）
        
        基于多个指标综合评分
        """
        score = 100
        
        # 波动率扣分
        if '年化波动率' in metrics:
            vol = metrics['年化波动率']
            if vol > 50:
                score -= 30
            elif vol > 30:
                score -= 20
            elif vol > 15:
                score -= 10
        
        # 最大回撤扣分
        if '最大回撤' in metrics:
            dd = abs(metrics['最大回撤'])
            if dd > 50:
                score -= 30
            elif dd > 30:
                score -= 20
            elif dd > 15:
                score -= 10
        
        # VaR扣分
        if 'VaR(95%)' in metrics:
            var = abs(metrics['VaR(95%)'])
            if var > 10:
                score -= 20
            elif var > 5:
                score -= 10
        
        # 夏普比率加分
        if '夏普比率' in metrics:
            sharpe = metrics['夏普比率']
            if sharpe > 2:
                score += 10
            elif sharpe > 1:
                score += 5
        
        return max(0, min(100, score))


def demo():
    """演示用法"""
    # 模拟股价数据
    np.random.seed(42)
    n = 252  # 一年交易日
    prices = 100 * np.exp(np.cumsum(np.random.randn(n) * 0.02))
    
    print("="*50)
    print("风险指标计算演示")
    print("="*50)
    
    # 计算所有指标
    metrics = RiskMetrics.calculate_all_metrics(prices)
    
    print("\n📊 风险指标:")
    print("-"*30)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    
    # 综合风险评分
    score = RiskMetrics.calculate_risk_score(metrics)
    level = RiskMetrics.risk_level(score)
    
    print(f"\n🎯 综合风险评分: {score:.1f}/100")
    print(f"   风险等级: {level}")


if __name__ == "__main__":
    demo()
