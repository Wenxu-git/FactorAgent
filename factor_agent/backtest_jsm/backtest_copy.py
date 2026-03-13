import time
import os
import sys
import copy
import re
import random
import json

import pandas as pd
import numpy as np
from IPython.display import clear_output

if '/home/aiuser/work/userlib' not in sys.path:
    sys.path.append('/home/aiuser/work/userlib')

import aiqtlib.loadpy as aiqtlib
from aiqtlib.exp_jsmB_v202512 import *
from dai import DataSource

S_DATE = (pd.Timestamp.now() - pd.offsets.YearBegin(6)).strftime('%Y-%m-%d')
E_DATE = aiqtlib.sys_tools.get_TradeDay(0) if pd.Timestamp.now().hour >= 17 else aiqtlib.sys_tools.get_TradeDay(1)


# ==============================================================================
# 基础算子
# ==============================================================================
def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mul(a, b):
    return a * b

def div(a, b):
    # 除法（防除零）
    return a / (b + 1e-8)

def sqrt(s):
    return np.sqrt(np.abs(s))

def cs_corr(a, b):
    """
    兼容原项目 cs_corr(x, y) 的截面相关定义：
    每个交易日做一次横截面相关，再广播回 DataFrame 形状。
    """
    if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
        b_aligned = b.reindex_like(a)
        corr_by_date = a.corrwith(b_aligned, axis=1)
        return pd.DataFrame(
            np.repeat(corr_by_date.values[:, None], a.shape[1], axis=1),
            index=a.index,
            columns=a.columns,
        )
    raise TypeError("cs_corr 仅支持 DataFrame 输入")


# ==============================================================================
# 因子引擎
# ==============================================================================
class JsmFactorEngine:
    def __init__(self, jsm_prefactor_list=None, START_DATE=S_DATE):
        if jsm_prefactor_list is None:
            jsm_prefactor_list = DataSource('jsm_precomputation_U').read(
                start_date='2025-08-15',
                end_date='2025-08-15'
            ).columns[2:].tolist()

        self.prefactor_dic = self.get_prefactor_data(jsm_prefactor_list, START_DATE)
        self.prefactor_dic_keys = list(self.prefactor_dic.keys())

    def factor_run(self, factor_str, p=False):
        dic = self.prefactor_dic
        if p:
            print('----------------\n', factor_str, '-->')

        try:
            for item in list(self.prefactor_dic.keys()):
                if any(target in factor_str for target in ['mrq(', 'lf(', 'lyr(', 'ttm(', 'yoy(', 'qoq(', 'ro(']) and item in factor_str:
                    factor_str = re.sub(rf'\b{re.escape(item)}\b', f'{item}', factor_str)
                elif item in factor_str:
                    factor_str = re.sub(rf'\b{re.escape(item)}\b', f'dic["{item}"]', factor_str)

            if p:
                print(factor_str)

            return eval(factor_str)

        except Exception as e:
            print(e)
            return None

    def get_prefactor_data(self, jsm_prefactor_list, START_DATE):
        print('init prefactor_data, rely on jsm_precomputation_U, need 60s')

        df_data = DataSource('jsm_precomputation_U').read(
            start_date=START_DATE,
            fields=jsm_prefactor_list
        )
        df_data = df_data.pivot(columns='instrument', index='date')

        prefactor_dic = {}
        for k in jsm_prefactor_list:
            prefactor_dic[k] = df_data[k]
            if k in ['in_sz800', 'in_sz1000', 'in_sz500', 'in_hs300']:
                prefactor_dic[k] = prefactor_dic[k].fillna(0)

        prefactor_dic['return_0'] = prefactor_dic['close_0'].pct_change()
        prefactor_dic['volume_0'] = prefactor_dic['volume_0'] * 100
        prefactor_dic['amount_0'] = prefactor_dic['amount_0'] * 1000
        return prefactor_dic


# ==============================================================================
# 表达式映射
# ==============================================================================
operators_maps = {
    # ---------------- Time Series ----------------
    "ts_delay"  : "shift",
    "ts_delta"  : "delta",
    "ts_mean"   : "mean",
    "ts_std"    : "std",
    "ts_sum"    : "ts_sum",
    "ts_max"    : "ts_max",
    "ts_min"    : "ts_min",
    "ts_median" : "median",
    "ts_rank"   : "ts_rank",
    "ts_corr"   : "correlation",
    "ts_decay_linear" : "ts_wma",

    # ---------------- Cross Section ----------------
    "cs_rank"   : "rank",
    "cs_scale"  : "cs_zscore",
    "cs_corr"   : "cs_corr",

    "abs_val" : "abs",
    "abs"     : "abs",
    "log"     : "log",
    "sign"    : "sign",

    'open'      : 'open_0',
    'high'      : 'high_0',
    'low'       : 'low_0',
    'close'     : 'close_0',
    'volume'    : 'volume_0',
    'amount'    : 'amount_0',
    'vwap'      : 'vwap_0',
    'turnover'  : 'turn_0',
}

func_keys = {
    "ts_delay", "ts_delta", "ts_mean", "ts_std", "ts_sum",
    "ts_max", "ts_min", "ts_median", "ts_rank", "ts_corr", "ts_decay_linear",
    "cs_rank", "cs_scale", "cs_corr", "abs_val", "abs", "log", "sign"
}

def convert_expression(expr):
    for k, v in operators_maps.items():
        if k in func_keys:
            expr = re.sub(rf"\b{k}\(", f"{v}(", expr)
        else:
            expr = re.sub(rf"\b{k}\b", v, expr)
    return expr



class AlphaBacktester:
    def __init__(self, data=None):
        self.data = data

    def calculate(
        self,
        expression,
        ret_delay=1,
        result_fields=None,
        start_date=None,
        end_date='2026-01-01',
        benchmark_id='SZ1000',
        filter_start_date='2022-01-01'
    ):
        result = run_backtest(
            data=self.data,
            expression=expression,
            result_fields=result_fields,
            start_date=start_date,
            end_date=end_date,
            benchmark_id=benchmark_id,
            filter_start_date=filter_start_date,
            ret_delay=ret_delay
        )

        if isinstance(result, dict) and "error" in result:
            return result

        mapping = {
            'ic_mean': 'IC_Mean',
            'icir': 'IC_IR',
            'rate_year': 'Annualized_Return_LS',
            'sharperatio': 'Sharpe_Ratio_LS',
            'rank_ic_mean': 'Rank_IC_Mean'
        }

        upper_result = {}
        for lower, upper in mapping.items():
            if lower in result:
                upper_result[upper] = result[lower]

        return upper_result

    def run_backtest(
        self,
        expression='',
        result_fields=None,
        start_date=None,
        end_date='2026-01-01',
        benchmark_id='SZ1000',
        filter_start_date='2022-01-01',
        ret_delay=1
    ):
        return run_backtest(
            data=self.data,
            expression=expression,
            result_fields=result_fields,
            start_date=start_date,
            end_date=end_date,
            benchmark_id=benchmark_id,
            filter_start_date=filter_start_date,
            ret_delay=ret_delay
        )


def run_backtest(
    data=None,
    expression='',
    result_fields=None,
    start_date=None,
    end_date='2026-01-01',
    benchmark_id='SZ1000',
    filter_start_date='2022-01-01',
    ret_delay=1
):
    try:
        # 默认字段
        if result_fields is None:
            result_fields = ['ic_mean', 'icir', 'rate_year', 'sharperatio','maxdraw']

        # 默认开始日期
        if start_date is None:
            start_date = S_DATE

        # 加载股票池数据（如果未提供）
        if data is None:
            data = pd.read_parquet('/home/aiuser/work/我的克隆策略/stock_data.parquet')

        if not isinstance(data, pd.DataFrame):
            raise ValueError("data 必须是 pandas DataFrame")

        if 'instrument' not in data.columns:
            raise ValueError("data 缺少必要列: instrument")

        if not expression or not isinstance(expression, str):
            raise ValueError("expression 不能为空，且必须为字符串")

        # 表达式转换
        exp_map = convert_expression(expression)

        # 初始化因子引擎
        jsmfe = JsmFactorEngine(START_DATE=start_date)

        # 计算因子
        factor_0 = jsmfe.factor_run(exp_map)

        if factor_0 is None:
            raise ValueError("因子计算失败，factor_0 为 None")

        if not isinstance(factor_0, pd.DataFrame):
            raise ValueError(f"因子计算结果不是 DataFrame，而是 {type(factor_0)}")

        # 股票池过滤：只保留 data 中出现且因子中存在的股票
        instruments = data['instrument'].dropna().unique().tolist()
        valid_instruments = [x for x in instruments if x in factor_0.columns]

        if not valid_instruments:
            raise ValueError("股票池 instrument 与因子列无交集")

        factor_0 = factor_0[valid_instruments]

        # 日期过滤
        factor_0.index = pd.to_datetime(factor_0.index)
        factor_0 = factor_0.loc[
            (factor_0.index > pd.to_datetime(filter_start_date)) &
            (factor_0.index < pd.to_datetime(end_date))
        ]

        if factor_0.empty:
            raise ValueError("过滤后因子数据为空")

        return run_factor_backtest_from_factor_df(
            factor_df=factor_0,
            result_fields=result_fields,
            benchmark_id=benchmark_id
        )

    except Exception as e:
        return {"error": str(e)}


def _to_scalar(value):
    if isinstance(value, pd.Series):
        if value.empty:
            return 0.0
        value = value.iloc[0]
    elif isinstance(value, pd.DataFrame):
        if value.empty:
            return 0.0
        value = value.iloc[0, 0]
    try:
        return float(value)
    except Exception:
        return 0.0


def extract_backtest_metrics(result_df, result_fields=None):
    if result_fields is None:
        result_fields = ['ic_mean', 'icir', 'rate_year', 'sharperatio', 'maxdraw']

    metrics = {}
    for field in result_fields:
        if field in result_df:
            metrics[field] = _to_scalar(result_df[field])
        else:
            print(f"[WARN] 字段 '{field}' 不在回测结果中，设置为 0")
            metrics[field] = 0.0
    return metrics


def run_factor_backtest_from_factor_df(
    factor_df: pd.DataFrame,
    result_fields=None,
    benchmark_id='SZ1000'
):
    if not isinstance(factor_df, pd.DataFrame):
        raise ValueError(f"factor_df 必须是 DataFrame，当前为 {type(factor_df)}")
    if factor_df.empty:
        raise ValueError("factor_df 为空，无法回测")

    bt_result = aiqtlib.backtest_engine.factor_backtest(
        factor_df,
        args={'show_plot': False, 'benchmark_id': benchmark_id}
    )
    return extract_backtest_metrics(bt_result, result_fields=result_fields)
