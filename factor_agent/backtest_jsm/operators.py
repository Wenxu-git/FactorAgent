import pandas as pd
import numpy as np

# 注意，如果希望加入新算子（比如 ts_decay_linear），需要做两步：
# 1. 告知 Agent: 在 src/operators/methods.py 中定义并注册它。这样 OperatorRegistry.get_prompt_docs() 就能自动把它加到 Prompt 里。
# 2. 告知回测引擎: 在 src/backtest/operators.py 中实现它的高性能 MultiIndex 版本。
# 需确保同步维护这两个文件。

def get_adapter_operators():
    """返回适配 MultiIndex 的算子字典"""

    # --- 辅助函数：对齐索引 ---
    def align(res, original_idx):
        if res.index.nlevels > original_idx.nlevels:
            res.index = res.index.droplevel(0)
        if not res.index.equals(original_idx):
            # 强行对齐，这比 reindex 快
            res.index = original_idx
        return res

    # --- 1. 时序算子 (GroupBy instrument) ---
    
    def ts_delay(s, d=1):
        return s.groupby(level='instrument').shift(d)

    def ts_delta(s, d=1):
        return s - s.groupby(level='instrument').shift(d)

    def ts_mean(s, d=10):
        res = s.groupby(level='instrument').rolling(d).mean()
        return align(res, s.index)

    def ts_std(s, d=10):
        res = s.groupby(level='instrument').rolling(d).std()
        return align(res, s.index)
    
    def ts_sum(s, d=10):
        res = s.groupby(level='instrument').rolling(d).sum()
        return align(res, s.index)

    def ts_max(s, d=10):
        res = s.groupby(level='instrument').rolling(d).max()
        return align(res, s.index)

    def ts_min(s, d=10):
        res = s.groupby(level='instrument').rolling(d).min()
        return align(res, s.index)

    def ts_rank(s, d=10):
        # 极速版 Rolling Rank
        res = s.groupby(level='instrument').rolling(d).rank(pct=True)
        return align(res, s.index)

    def ts_corr(s1, s2, d=10):
        # 1. 转为宽表 (行=Date, 列=Instrument)
        # 我们的索引是 (instrument, date)，所以 unstack instrument
        s1_wide = s1.unstack(level='instrument')
        s2_wide = s2.unstack(level='instrument')
        
        # 2. 向量化滚动相关性 (会自动列对列计算: s1_stockA vs s2_stockA)
        res_wide = s1_wide.rolling(window=d).corr(s2_wide)
        
        # 3. 还原为长表并对齐索引
        # stack 后索引变成 (date, instrument)，需要 swaplevel 变回 (instrument, date)
        # reindex 确保顺序与原始输入完全一致
        res = res_wide.stack().swaplevel().reindex(s1.index)
        return res
    
    # 增加 ts_decay_linear (常用)
    def ts_decay_linear(s, d=10):
        # 简单实现：加权移动平均
        weights = np.arange(1, d + 1)
        def weighted_mean(x):
            return np.average(x, weights=weights)
        res = s.groupby(level='instrument').rolling(d).apply(weighted_mean, raw=True)
        return align(res, s.index)


    # --- 2. 截面算子 (GroupBy date) ---

    def cs_rank(s):
        return s.groupby(level='date').rank(pct=True)

    def cs_scale(s): # Z-Score
        mean = s.groupby(level='date').transform('mean')
        std = s.groupby(level='date').transform('std')
        return (s - mean) / (std + 1e-8)

    # --- 3. 基础数学算子 (Numpy Vectorized) ---
    
    def log(s): return np.log(np.abs(s).replace(0, np.nan))
    def sqrt(s): return np.sqrt(np.abs(s))
    def abs_val(s): return np.abs(s)
    def sign(s): return np.sign(s)
    # 兼容
    def div(x, y): return x / y.replace(0, np.nan)
    def add(x, y): return x + y
    def sub(x, y): return x - y
    def mul(x, y): return x * y

    return locals()
