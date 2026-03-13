import pandas as pd
import numpy as np
from .interface import BaseBacktestEngine
from .data_loader import DataLoader
from .operators import get_adapter_operators
from typing import Dict

class VectorizedBacktester(BaseBacktestEngine):
    def __init__(self):
        self.loader = DataLoader() # 获取单例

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
        """计算 IC, IR, Turnover, Returns"""
        # 强制对齐，避免索引不匹配
        factor = factor.reindex(ret_next.index)

        # 对齐数据
        valid_df = pd.concat([factor, ret_next], axis=1).dropna()
        valid_df.columns = ['factor', 'ret']
        
        if valid_df.empty:
            return {"error": "Insufficient data after alignment"}

        # 转宽表加速计算
        try:
            f_wide = valid_df['factor'].unstack(level='instrument')
            r_wide = valid_df['ret'].unstack(level='instrument')
            
            # --- 1. IC 体系 ---
            ic_series = f_wide.corrwith(r_wide, axis=1)
            rank_ic_series = f_wide.rank(axis=1).corrwith(r_wide.rank(axis=1), axis=1)
            
            ic_mean = ic_series.mean()
            ic_std = ic_series.std()
            icir = ic_mean / ic_std if ic_std != 0 else 0
            rank_ic_mean = rank_ic_series.mean()
            ic_direction = 1.0 if ic_mean > 0 else -1.0
            
            # --- 2. 收益体系 (Long-Short) ---
            # 每日多空收益
            def get_ls_ret(f_row, r_row, ic_direction):
                valid_mask = ~np.isnan(f_row) & ~np.isnan(r_row)
                if np.sum(valid_mask) < 10: 
                    return 0.0
                try:
                    f_valid = f_row[valid_mask]
                    r_valid = r_row[valid_mask]
                    q_high = np.percentile(f_valid, 90)
                    q_low = np.percentile(f_valid, 10)
                    long_ret = r_valid[f_valid >= q_high].mean()
                    short_ret = r_valid[f_valid <= q_low].mean()
                    return ic_direction * (long_ret - short_ret)
                except:
                    return np.nan
            
            # 使用列表推导加速
            ls_ret_series = pd.Series([get_ls_ret(f_wide.iloc[i].values, r_wide.iloc[i].values, ic_direction) 
                                  for i in range(len(f_wide))], index=f_wide.index)
            
            ls_mean_daily = ls_ret_series.mean()
            ls_std_daily = ls_ret_series.std()
            ls_ret_ann = ls_mean_daily * 252 
            ls_sharpe = (ls_mean_daily / ls_std_daily * np.sqrt(252)) if ls_std_daily != 0 else 0
            cum_ret = (1 + ls_ret_series.fillna(0)).cumprod()
            max_dd = ((cum_ret - cum_ret.cummax()) / cum_ret.cummax()).min()
            
            # 计算换手率
            # 模拟持仓：每天持有因子值最大的 Top 20% (假设做多组合)
            # 或者更简单：归一化为多空权重，Sum(Abs(Weight)) = 200% 或 100%
            # 这里使用“标准化权重”计算法：
            # 1. 因子去均值
            f_demean = f_wide.sub(f_wide.mean(axis=1), axis=0)
            # 2. 绝对值归一化 (每天总多头权重+1，总空头权重-1，总绝对权重2)
            weights = f_demean.div(f_demean.abs().sum(axis=1), axis=0)
            # 3. 填充 NaN 为 0 (未持仓)
            weights = weights.fillna(0)
            # 4. 计算相邻两天的权重变化绝对值之和
            daily_turnover = weights.diff().abs().sum(axis=1)
            # 5. 平均换手率 (单边) = 总变动 / 2
            turnover_rate = daily_turnover.mean() / 2.0

        except Exception as e:
            return {"error": f"Metrics calculation failed: {str(e)}"}
        
        # 清理内存
        import gc
        del f_wide, r_wide, valid_df
        gc.collect()
        print('Garbage collection done.')
        
        return {
            "ic": round(float(ic_mean), 4),
            "icir": round(float(icir), 4),
            "rank_ic": round(float(rank_ic_mean), 4),
            "ls_ret_ann": round(float(ls_ret_ann), 4),
            "ls_sharpe": round(float(ls_sharpe), 4),
            "max_dd": round(float(max_dd), 4),
            "turnover": round(float(turnover_rate), 4)
        }
    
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