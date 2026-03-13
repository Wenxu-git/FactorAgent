import pandas as pd
import numpy as np
from .interface import BaseBacktestEngine
from .data_loader import DataLoader
from .operators import get_adapter_operators
from typing import Dict

_JSM_BACKTEST_COPY_IMPORT_ERROR = None
try:
    from src.backtest_jsm.backtest_copy import run_factor_backtest_from_factor_df
    JSM_BACKTEST_COPY_AVAILABLE = True
except Exception as e:
    JSM_BACKTEST_COPY_AVAILABLE = False
    _JSM_BACKTEST_COPY_IMPORT_ERROR = e

class VectorizedBacktester(BaseBacktestEngine):
    def __init__(
        self,
        benchmark_id: str = 'SZ1000',
        result_fields: list = None
    ):
        self.loader = DataLoader() # 获取单例
        self.benchmark_id = benchmark_id
        self.result_fields = result_fields or ['ic_mean', 'icir', 'rate_year', 'sharperatio', 'maxdraw']

    def _clean_factor(self, factor_raw):
        """
        极速清洗：Unstack -> Numpy Clip/ZScore -> Stack
        """
        try:
            # 转宽表: Index=Date, Cols=Instrument
            # 注意: 我们的 index 是 (instrument, date)，所以 unstack(level='instrument')
            factor_matrix = factor_raw.unstack(level='instrument')
        except Exception:
            # 如果无法转宽表（如索引重复），直接返回
            return factor_raw

        vals = factor_matrix.values
        
        with np.errstate(invalid='ignore', divide='ignore'):
            # 1. 去极值 (3-sigma)
            means = np.nanmean(vals, axis=1, keepdims=True)         # 这里的 nanmean 如果遇到全 NaN 行会报 Warning 并返回 NaN，这是安全的
            stds = np.nanstd(vals, axis=1, keepdims=True)
            vals = np.clip(vals, means - 3*stds, means + 3*stds)    # 如果 std 为 NaN (全空行)，upper/lower 也会是 NaN，clip 结果也是 NaN，安全
            
            # 2. 标准化 (Z-Score)
            means = np.nanmean(vals, axis=1, keepdims=True)
            stds = np.nanstd(vals, axis=1, keepdims=True)
            # stds = np.where(np.nan_to_num(stds) == 0, 1.0, stds)
            stds = np.where(np.nan_to_num(stds) == 0, np.nan, stds)
            vals_norm = (vals - means) / stds
        
        # 还原
        df_clean = pd.DataFrame(vals_norm, index=factor_matrix.index, columns=factor_matrix.columns)
        # stack 后变成 (date, instrument)，需要 swaplevel 变回 (instrument, date) 以匹配原始索引
        return df_clean.stack().swaplevel().sort_index()

    def _calc_metrics(self, factor, ret_next):
        """调用 backtest_copy 的回测计算逻辑生成指标"""
        del ret_next

        if not JSM_BACKTEST_COPY_AVAILABLE:
            return {"error": f"JSM backtest_copy 不可用: {_JSM_BACKTEST_COPY_IMPORT_ERROR}"}

        try:
            factor_df = factor.unstack(level='instrument')
            factor_df.index = pd.to_datetime(factor_df.index)
            factor_df = factor_df.sort_index()
            factor_df = factor_df.replace([np.inf, -np.inf], np.nan)
            factor_df = factor_df.dropna(how='all', axis=0).dropna(how='all', axis=1)

            if factor_df.empty:
                return {"error": "因子矩阵为空，无法进行回测"}

            return run_factor_backtest_from_factor_df(
                factor_df=factor_df,
                result_fields=self.result_fields,
                benchmark_id=self.benchmark_id
            )
        except Exception as e:
            return {"error": f"Metrics calculation failed: {str(e)}"}
    
    def run(self, expression: str) -> Dict[str, float]:
        data = self.loader.get_data()
        
        # 1. 注入环境
        # 将 DataFrame 的列转为 Series 注入 locals
        # 注意：这里我们使用 data[col] 直接获取 Series，索引完全对齐
        context = {col: data[col] for col in data.columns}
        context.update(get_adapter_operators())
        
        try:
            # 2. 计算因子 (Vectorized Eval)
            # 使用安全的 globals (空) 和丰富的 locals
            factor_raw = eval(expression, {}, context)
            
            if not isinstance(factor_raw, pd.Series):
                return {"error": "Expression did not return a Series"}

            # 3. 清洗
            factor_clean = self._clean_factor(factor_raw)
            
            # 4. 计算指标
            metrics = self._calc_metrics(factor_clean, self.loader.get_next_ret())
            return metrics

        except Exception as e:
            return {"error": f"Backtest Runtime Error: {str(e)}"}
