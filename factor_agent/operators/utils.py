# src/operators/utils.py
import pandas as pd
from functools import wraps

def apply_by_instrument(func):
    """
    装饰器：确保时序算子在MultiIndex DataFrame上按instrument分组执行。
    用于将 DataFrame -> DataFrame 的操作，转换为 Series -> Series 后再重新组合。
    """
    @wraps(func) # 保留原函数的元信息，便于 inspect.signature
    def wrapper(df_or_series, *args, **kwargs):
        if not isinstance(df_or_series, pd.DataFrame) and not isinstance(df_or_series, pd.Series):
            raise TypeError(f"Input must be pandas Series or DataFrame, got {type(df_or_series)}")

        # 如果是 MultiIndex，按 instrument 分组应用
        if isinstance(df_or_series.index, pd.MultiIndex) and 'instrument' in df_or_series.index.names:
            # group_keys=False 避免在结果中添加分组键，保持原始索引结构
            return df_or_series.groupby(level='instrument', group_keys=False).apply(
                lambda x: func(x, *args, **kwargs)
            )
        elif isinstance(df_or_series, pd.Series) and isinstance(df_or_series.index, pd.MultiIndex):
            # 处理 Series 类型的 MultiIndex (例如 df['close'] 这种)
            return df_or_series.groupby(level='instrument', group_keys=False).apply(
                lambda x: func(x, *args, **kwargs)
            )
        else:
            # 如果是普通的 DataFrame 或 Series，直接应用
            return func(df_or_series, *args, **kwargs)
    return wrapper
