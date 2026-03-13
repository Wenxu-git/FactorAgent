import numpy as np
import pandas as pd
from .registry import OperatorRegistry

# --- Element-wise ---
@OperatorRegistry.register('add')
def add(x, y): return x + y

@OperatorRegistry.register('sub')
def sub(x, y): return x - y

@OperatorRegistry.register('mul')
def mul(x, y): return x * y

@OperatorRegistry.register('div')
def div(x, y): return x / y.replace(0, np.nan)

@OperatorRegistry.register('abs')
def abs_val(x): return np.abs(x)

@OperatorRegistry.register('log')
def log(x): return np.log(np.abs(x).replace(0, np.nan))

@OperatorRegistry.register('sqrt')
def sqrt(x): return np.sqrt(np.abs(x))

@OperatorRegistry.register('sign')
def sign(x): return np.sign(x)

# --- Time-Series ---
@OperatorRegistry.register('ts_delay')
def ts_delay(x, d=1): return x.shift(d)

@OperatorRegistry.register('ts_delta')
def ts_delta(x, d=1): return x - x.shift(d)

@OperatorRegistry.register('ts_mean')
def ts_mean(x, d=10): return x.rolling(d).mean()

@OperatorRegistry.register('ts_std')
def ts_std(x, d=10): return x.rolling(d).std()

@OperatorRegistry.register('ts_sum')
def ts_sum(x, d=10): return x.rolling(d).sum()

@OperatorRegistry.register('ts_max')
def ts_max(x, d=10): return x.rolling(d).max()

@OperatorRegistry.register('ts_min')
def ts_min(x, d=10): return x.rolling(d).min()

@OperatorRegistry.register('ts_median')
def ts_median(x, d=10): return x.rolling(d).median()

@OperatorRegistry.register('ts_rank')
def ts_rank(x, d=10): 
    return x.rolling(d).apply(lambda s: pd.Series(s).rank(pct=True).iloc[-1])

@OperatorRegistry.register('ts_corr')
def ts_corr(x, y, d=10): return x.rolling(d).corr(y)

# --- Cross-Section ---
@OperatorRegistry.register('cs_rank')
def cs_rank(x): return x.rank(axis=1, pct=True)

@OperatorRegistry.register('cs_scale')
def cs_scale(x): # Z-Score
    return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0)

@OperatorRegistry.register('cs_corr')
def cs_corr(x, y): return x.corrwith(y, axis=1) # Returns Series, broadcastable