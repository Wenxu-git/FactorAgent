from typing import Dict
from .data_loader import DataLoader
from .engine import VectorizedBacktester

class BacktestAdapter:
    def __init__(self, data_path: str, ret_delay: int = 1):
        # 初始化时加载数据
        self.loader = DataLoader()
        self.loader.load_data(data_path, ret_delay=ret_delay)
        self.engine = VectorizedBacktester()    # 初始化引擎 (未来可以根据配置替换为其他引擎)

    def run_backtest(self, expression: str) -> Dict[str, float]:
        """
        运行回测的主入口.
        """
        if not expression:
            return {"error": "Empty expression"}
            
        return self.engine.run(expression)
