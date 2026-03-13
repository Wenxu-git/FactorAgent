"""
JSM Backtest Adapter - 适配 Orchestrator 调用的回测适配器
"""
from typing import Dict

from .engine import (
    JsmBacktester,
    BACKTEST_COPY_AVAILABLE,
    _BACKTEST_COPY_IMPORT_ERROR,
)


class JsmBacktestAdapter:
    """
    JSM 回测适配器，提供与 BacktestAdapter 相同的接口

    这个适配器封装了 JsmBacktester，使其可以无缝替换 Orchestrator 中的
    原有 BacktestAdapter。
    """

    def __init__(
        self,
        data_path: str = None,
        ret_delay: int = 1,
        start_date: str = None,
        end_date: str = None,
        benchmark_id: str = 'SZ1000',
        filter_start_date: str = '2022-01-01',
        stock_pool_path: str = None
    ):
        """
        初始化 JSM 回测适配器

        Args:
            data_path: 数据路径（保持接口兼容，JSM 引擎使用 stock_pool_path）
            ret_delay: 收益延迟天数
            start_date: 回测开始日期
            end_date: 回测结束日期
            benchmark_id: 基准指数代码
            filter_start_date: 因子过滤开始日期
            stock_pool_path: 股票池数据路径 (parquet文件)
        """
        if not BACKTEST_COPY_AVAILABLE:
            raise ImportError(
                f"src/backtest_jsm/backtest_copy.py 不可用，无法启用复制版回测逻辑: {_BACKTEST_COPY_IMPORT_ERROR}"
            )

        # 保存参数（保持与 BacktestAdapter 的接口兼容）
        self.data_path = data_path
        self.ret_delay = ret_delay
        self.stock_pool_path = stock_pool_path or data_path

        # 初始化引擎
        self.engine = JsmBacktester(
            start_date=start_date,
            end_date=end_date,
            benchmark_id=benchmark_id,
            filter_start_date=filter_start_date,
            stock_pool_path=self.stock_pool_path
        )

    def run_backtest(self, expression: str) -> Dict[str, float]:
        """
        运行回测的主入口（与 BacktestAdapter 接口一致）

        Args:
            expression: 因子表达式字符串

        Returns:
            包含回测指标的字典，失败时包含 'error' 键
        """
        if not expression:
            return {"error": "Empty expression"}

        return self.engine.run_backtest(expression, ret_delay=self.ret_delay)

    # 别名方法，保持与 engine 一致的调用方式
    def run(self, expression: str) -> Dict[str, float]:
        """run_backtest 的别名"""
        return self.run_backtest(expression)
