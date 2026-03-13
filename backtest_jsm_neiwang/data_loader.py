import pandas as pd
import numpy as np
import os

class DataLoader:
    _instance = None
    _data = None
    _next_ret = None # 预计算的下期收益率

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DataLoader, cls).__new__(cls)
        return cls._instance
    
    def load_data(self, file_path: str, ret_delay: int = 1):
        """加载全量数据并驻留内存"""
        if self._data is not None:
            return # 避免重复加载
        print(f"Loading backtest data from {file_path}...")

        try:
            # 支持 CSV 和 Parquet
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith('.parquet'):
                df = pd.read_parquet(file_path)
            else:
                raise ValueError("Unsupported file format. Use CSV or Parquet.")
            
            # 1. 内存优化
            float_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'vwap', 'turnover', 'cap']
            for col in float_cols:
                if col in df.columns:
                    df[col] = df[col].astype('float32')
            
            # 2. 索引优化 (MultiIndex: instrument, date)
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])

            # 设置 MultiIndex 并排序，这对 GroupBy 性能至关重要
            df = df.set_index(['instrument', 'date']).sort_index()

            self._data = df
            
            # 3. 预计算下期收益率 (用于 IC 计算)
            # 这里采用简单逻辑: Close_next / Close_current - 1
            # 注意: 计算完后立刻存起来，绝不放入 self._data 供 eval 使用
            self._next_ret = df.groupby(level='instrument')['close'].shift(-ret_delay) / df['close'] - 1
            self._next_ret.name = 'ret_next'

            print("Data loaded and prepared successfully.")

        except Exception as e:
            print(f"Error loading data: {e}")
            raise
    
    def get_data(self):
        """获取行情数据 (OHLCV)"""
        if self._data is None:
            raise RuntimeError("Data not loaded. Call load_data() first.")
        return self._data
    
    def get_next_ret(self):
        """获取下期收益率 (用于评估)"""
        if self._next_ret is None:
            raise RuntimeError("Data not loaded. Call load_data() first.")
        return self._next_ret
