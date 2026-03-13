"""
JSM Backtest Engine
- 以 backtest_copy.py 为唯一回测实现
- 对外保留 BaseBacktestEngine 接口
"""
from typing import Dict

import pandas as pd

try:
    from . import backtest_copy as backtest_impl
    BACKTEST_COPY_AVAILABLE = True
    _BACKTEST_COPY_IMPORT_ERROR = None
except Exception as e:
    backtest_impl = None
    BACKTEST_COPY_AVAILABLE = False
    _BACKTEST_COPY_IMPORT_ERROR = e

# 兼容 adapter 中的可用性检查
AIQTLIB_AVAILABLE = BACKTEST_COPY_AVAILABLE

from src.backtest.interface import BaseBacktestEngine


class JsmBacktester(BaseBacktestEngine):
    """
    基于 backtest_copy.py 的回测引擎薄封装。
    """

    def __init__(
        self,
        start_date: str = None,
        end_date: str = None,
        benchmark_id: str = "SZ1000",
        filter_start_date: str = "2022-01-01",
        result_fields: list = None,
        stock_pool_path: str = None,
    ):
        if not BACKTEST_COPY_AVAILABLE:
            raise ImportError(
                f"无法导入 src.backtest_jsm.backtest_copy.py: {_BACKTEST_COPY_IMPORT_ERROR}"
            )

        if start_date is None:
            start_date = (pd.Timestamp.now() - pd.offsets.YearBegin(6)).strftime("%Y-%m-%d")
        if end_date is None:
            # 直接沿用 backtest_copy 的默认交易日逻辑
            end_date = backtest_impl.E_DATE
        if result_fields is None:
            result_fields = ["ic_mean", "icir", "rate_year", "sharperatio", "maxdraw"]

        self.start_date = start_date
        self.end_date = end_date
        self.benchmark_id = benchmark_id
        self.filter_start_date = filter_start_date
        self.result_fields = result_fields
        self.stock_pool_path = stock_pool_path

        self._stock_pool_data = None

    @property
    def stock_pool_data(self) -> pd.DataFrame:
        """延迟加载股票池数据；未配置路径则按 backtest_copy 默认行为处理。"""
        if self._stock_pool_data is None and self.stock_pool_path:
            print(f"Loading stock pool data from {self.stock_pool_path}...")
            self._stock_pool_data = pd.read_parquet(self.stock_pool_path)
        return self._stock_pool_data

    def run(self, expression: str) -> Dict[str, float]:
        return self.run_backtest(expression)

    def run_backtest(
        self,
        expression: str,
        start_date: str = None,
        end_date: str = None,
        benchmark_id: str = None,
        filter_start_date: str = None,
        ret_delay: int = 1,
        verbose: bool = False,
    ) -> Dict[str, float]:
        del verbose  # backtest_copy 未使用该参数

        start_date = start_date or self.start_date
        end_date = end_date or self.end_date
        benchmark_id = benchmark_id or self.benchmark_id
        filter_start_date = filter_start_date or self.filter_start_date

        if not expression or not isinstance(expression, str):
            return {"error": "expression 不能为空，且必须为字符串"}

        try:
            result = backtest_impl.run_backtest(
                data=self.stock_pool_data,
                expression=expression,
                result_fields=self.result_fields,
                start_date=start_date,
                end_date=end_date,
                benchmark_id=benchmark_id,
                filter_start_date=filter_start_date,
                ret_delay=ret_delay,
            )
            if isinstance(result, dict):
                return result
            return {"error": f"backtest_copy 返回了非字典结果: {type(result)}"}
        except Exception as e:
            return {"error": str(e)}
