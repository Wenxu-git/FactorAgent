from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseBacktestEngine(ABC):
    """回测引擎抽象基类"""
    
    @abstractmethod
    def run(self, expression: str) -> Dict[str, float]:
        """
        运行回测并返回指标字典.
        
        Args:
            expression (str): 单行因子表达式.
            
        Returns:
            Dict[str, float]: 包含 'ic', 'ir', 'turnover', 'returns' 等指标的字典.
            如果失败，必须返回包含 'error' 键的字典.
        """
        pass
