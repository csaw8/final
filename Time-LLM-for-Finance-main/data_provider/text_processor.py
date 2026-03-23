"""
文本数据处理模块
用于处理金融新闻、政策文件等文本数据
"""

import os
import json
import re
from datetime import datetime
from typing import List, Dict, Optional

class TextDataProcessor:
    """金融文本数据处理器"""
    
    def __init__(self, text_dir="./dataset/text/"):
        self.text_dir = text_dir
        os.makedirs(text_dir, exist_ok=True)
        
        # 预定义的政策关键词
        self.policy_keywords = {
            '加息': ['加息', '降息', '利率', 'LPR', '麻辣粉', 'SLF'],
            '降准': ['降准', '降准', '准备金率', '麻辣粉'],
            '监管': ['监管', '证监会', '银保监会', '金融监管'],
            '财政': ['财政', '减税', '增税', '预算', '国债'],
            '贸易': ['贸易战', '关税', '出口', '进口', '中美'],
            '疫情': ['疫情', '新冠', '防控', '隔离'],
            'tech': ['科技', '芯片', '人工智能', '5G'],
            '能源': ['石油', '天然气', '电价', '新能源'],
        }
        
        # 风险关键词
        self.risk_keywords = [
            '风险', '违约', '暴跌', '跳水', '崩盘', '危机',
            '亏损', '下跌', '利空', '警示', '调查', '处罚'
        ]
        
        # 机会关键词
        self.opportunity_keywords = [
            '利好', '上涨', '暴涨', '突破', '创新高', '增持',
            '业绩增长', '订单', '合作', '获批', '政策支持'
        ]
    
    def analyze_sentiment(self, text: str) -> Dict:
        """
        分析文本情感
        
        Returns:
        --------
        Dict: {
            'sentiment': 'positive'/'negative'/'neutral',
            'score': float,  # -1到1之间
            'risk_level': 'high'/'medium'/'low',
            'keywords': List[str]
        }
        """
        text = text.lower()
        
        # 统计风险词和机会词
        risk_count = sum(1 for word in self.risk_keywords if word in text)
        opportunity_count = sum(1 for word in self.opportunity_keywords if word in text)
        
        # 计算情感得分
        score = (opportunity_count - risk_count) / max(opportunity_count + risk_count, 1)
        
        # 判断情感
        if score > 0.2:
            sentiment = 'positive'
        elif score < -0.2:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        # 风险等级
        if risk_count >= 3:
            risk_level = 'high'
        elif risk_count >= 1:
            risk_level = 'medium'
        else:
            risk_level = 'low'
        
        return {
            'sentiment': sentiment,
            'score': score,
            'risk_level': risk_level,
            'risk_count': risk_count,
            'opportunity_count': opportunity_count
        }
    
    def extract_policy_keywords(self, text: str) -> List[Dict]:
        """
        提取政策相关关键词
        
        Returns:
        --------
        List[Dict]: [{'category': '加息', 'keywords': ['LPR'], 'count': 1}]
        """
        results = []
        
        for category, keywords in self.policy_keywords.items():
            found = [kw for kw in keywords if kw in text]
            if found:
                results.append({
                    'category': category,
                    'keywords': found,
                    'count': len(found)
                })
        
        return results
    
    def create_text_prompt(self, texts: List[Dict]) -> str:
        """
        根据文本创建Prompt
        
        Parameters:
        -----------
        texts : List[Dict]
            文本列表，每项包含 'date', 'title', 'content'
        
        Returns:
        --------
        str: 格式化后的Prompt
        """
        if not texts:
            return "近期无重大新闻事件。"
        
        # 按日期排序
        texts = sorted(texts, key=lambda x: x.get('date', ''), reverse=True)
        
        # 取最近的几条
        recent_texts = texts[:5]
        
        prompt_parts = []
        
        # 情感分析摘要
        sentiments = [self.analyze_sentiment(t.get('content', '')) for t in recent_texts]
        positive = sum(1 for s in sentiments if s['sentiment'] == 'positive')
        negative = sum(1 for s in sentiments if s['sentiment'] == 'negative')
        
        if positive > negative:
            sentiment_summary = "市场情绪偏向乐观"
        elif negative > positive:
            sentiment_summary = "市场情绪偏向谨慎"
        else:
            sentiment_summary = "市场情绪较为中性"
        
        prompt_parts.append(f"近期市场情绪: {sentiment_summary}")
        
        # 政策事件
        all_policies = []
        for text in recent_texts:
            policies = self.extract_policy_keywords(text.get('content', ''))
            all_policies.extend(policies)
        
        if all_policies:
            categories = list(set(p['category'] for p in all_policies))
            prompt_parts.append(f"关注政策领域: {', '.join(categories)}")
        
        # 重要新闻摘要
        for i, text in enumerate(recent_texts[:3]):
            title = text.get('title', '无标题')
            date = text.get('date', '')
            prompt_parts.append(f"{date} - {title}")
        
        return "；".join(prompt_parts)
    
    def save_texts(self, texts: List[Dict], filename: str):
        """保存文本数据到JSON文件"""
        filepath = os.path.join(self.text_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(texts, f, ensure_ascii=False, indent=2)
        print(f"文本数据已保存到: {filepath}")
    
    def load_texts(self, filename: str) -> List[Dict]:
        """从JSON文件加载文本数据"""
        filepath = os.path.join(self.text_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []


class PromptTemplate:
    """Prompt模板类"""
    
    @staticmethod
    def stock_forecast_prompt(
        stock_name: str,
        stock_code: str,
        history_summary: str,
        text_prompt: str,
        pred_len: int
    ) -> str:
        """
        股票预测Prompt模板
        
        Parameters:
        -----------
        stock_name : str
            股票名称
        stock_code : str
            股票代码
        history_summary : str
            历史数据摘要（统计信息）
        text_prompt : str
            文本Prompt（新闻、政策等）
        pred_len : int
            预测长度
        
        Returns:
        --------
        str: 完整的Prompt
        """
        prompt = f"""
<|start_prompt|>
股票信息: {stock_name} ({stock_code})
任务: 预测该股票未来{pred_len}个交易日的价格走势

历史数据统计:
{history_summary}

近期市场信息:
{text_prompt}

请基于以上信息，分析该股票未来{pred_len}个交易日的可能走势，并给出预测。
<|end_prompt|>
"""
        return prompt
    
    @staticmethod
    def risk_assessment_prompt(
        stock_name: str,
        prediction: List[float],
        text_prompt: str
    ) -> str:
        """
        风险评估Prompt模板
        """
        pred_str = ", ".join([f"{p:.2f}" for p in prediction[:5]])
        
        prompt = f"""
<|start_prompt|>
股票: {stock_name}
预测价格序列（前5个）: {pred_str}...

基于上述预测和市场信息，请评估该股票的风险等级，并给出风险管理建议。
<|end_prompt|>
"""
        return prompt


def demo():
    """演示用法"""
    processor = TextDataProcessor()
    
    # 模拟新闻数据
    sample_texts = [
        {
            'date': '2024-01-15',
            'title': '央行降准释放流动性',
            'content': '中国人民银行宣布降准0.5个百分点，释放长期流动性约1万亿元。此举有利于降低金融机构融资成本，支持实体经济发展。'
        },
        {
            'date': '2024-01-14',
            'title': '证监会加强市场监管',
            'content': '证监会发布新规，加强上市公司信息披露监管。市场分析认为这将有助于规范市场秩序，保护投资者利益。'
        },
        {
            'date': '2024-01-13',
            'title': '科技板块遭遇回调',
            'content': '今日科技板块普遍下跌，多只热门股票跌幅超5%。分析师提醒注意短期风险。'
        }
    ]
    
    print("="*50)
    print("文本情感分析演示")
    print("="*50)
    
    for text in sample_texts:
        result = processor.analyze_sentiment(text['content'])
        print(f"\n标题: {text['title']}")
        print(f"情感: {result['sentiment']}")
        print(f"得分: {result['score']:.2f}")
        print(f"风险等级: {result['risk_level']}")
    
    print("\n" + "="*50)
    print("创建Prompt演示")
    print("="*50)
    
    prompt = processor.create_text_prompt(sample_texts)
    print(prompt)


if __name__ == "__main__":
    demo()
