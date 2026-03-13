import os
import sys
import re
from typing import Dict

import pandas as pd
import numpy as np
from dai import DataSource
if '/home/aiuser/work/userlib' not in sys.path:
    sys.path.append('/home/aiuser/work/userlib')

import aiqtlib.loadpy as aiqtlib
from aiqtlib.exp_jsmB_v202512 import *

from .interface import BaseBacktestEngine
from .data_loader import DataLoader


S_DATE = (pd.Timestamp.now() - pd.offsets.YearBegin(6)).strftime('%Y-%m-%d')
E_DATE = aiqtlib.sys_tools.get_TradeDay(0) if pd.Timestamp.now().hour >= 17 else aiqtlib.sys_tools.get_TradeDay(1)


def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mul(a, b):
    return a * b

def div(a, b):
    return a / (b + 1e-8)

def sqrt(s):
    return np.sqrt(np.abs(s))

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


operators_maps = {
    # ---------------- Time Series ----------------
    "ts_delay": "shift",
    "ts_delta": "delta",
    "ts_mean": "mean",
    "ts_std": "std",
    "ts_sum": "ts_sum",
    "ts_max": "ts_max",
    "ts_min": "ts_min",
    "ts_median": "median",
    "ts_rank": "ts_rank",
    "ts_decay_linear" : "ts_wma",

    # ---------------- Cross Section ----------------
    "cs_rank"   : "rank",
    "cs_scale"  : "cs_zscore",

    "abs_val" : "abs",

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
    "ts_max", "ts_min", "ts_median", "ts_rank", "ts_corr",
    "cs_rank", "cs_scale", "abs_val"
}

def convert_expression(expr):
    for k, v in operators_maps.items():
        if k in func_keys:
            expr = re.sub(rf"\b{k}\(", f"{v}(", expr)
        else:
            expr = re.sub(rf"\b{k}\b", v, expr)
    return expr


class VectorizedBacktester(BaseBacktestEngine):
    def __init__(self):
        self.loader = DataLoader()

    def _run_backtest(
        self,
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
            if result_fields is None:
                result_fields = ['ic_mean', 'icir', 'rate_year', 'sharperatio', 'rank_ic_mean']

            if start_date is None:
                start_date = S_DATE

            if data is None:
                raise ValueError("data 不能为空")

            if not isinstance(data, pd.DataFrame):
                raise ValueError("data 必须是 pandas DataFrame")

            if 'instrument' not in data.columns:
                raise ValueError("data 缺少必要列: instrument")

            if not expression or not isinstance(expression, str):
                raise ValueError("expression 不能为空，且必须为字符串")

            # 1. 转换表达式
            exp_map = convert_expression(expression)

            # 2. 初始化因子引擎
            jsmfe = JsmFactorEngine(START_DATE=start_date)

            # 3. 运行因子计算
            factor_0 = jsmfe.factor_run(exp_map)

            if factor_0 is None:
                raise ValueError("因子计算失败，factor_0 为 None")

            if not isinstance(factor_0, pd.DataFrame):
                raise ValueError(f"因子计算结果不是 DataFrame，而是 {type(factor_0)}")

            # 4. 股票池过滤
            instruments = data['instrument'].dropna().unique().tolist()
            valid_instruments = [x for x in instruments if x in factor_0.columns]

            if not valid_instruments:
                raise ValueError("股票池 instrument 与因子列无交集")

            factor_0 = factor_0[valid_instruments]

            # 5. 日期过滤
            factor_0.index = pd.to_datetime(factor_0.index)
            factor_0 = factor_0.loc[
                (factor_0.index > pd.to_datetime(filter_start_date)) &
                (factor_0.index < pd.to_datetime(end_date))
            ]

            if factor_0.empty:
                raise ValueError("过滤后因子数据为空")

            # 6. 调用你原项目中的回测引擎
            df = aiqtlib.backtest_engine.factor_backtest(
                factor_0,
                args={
                    'show_plot': False,
                    'benchmark_id': benchmark_id
                }
            )

            # 7. 提取结果，字段全部以你的回测为主
            test_res = {}
            for field in result_fields:
                if field in df:
                    test_res[field] = df[field]
                else:
                    test_res[field] = 0.0

            return test_res

        except Exception as e:
            return {"error": str(e)}

    def run(self, expression: str) -> Dict[str, float]:
        data = self.loader.get_data()
        ret_delay = self.loader.get_ret_delay()

        return self._run_backtest(
            data=data,
            expression=expression,
            result_fields=['ic_mean', 'icir', 'rate_year', 'sharperatio', 'maxdraw'],
            start_date=S_DATE,
            end_date='2026-01-01',
            benchmark_id='SZ1000',
            filter_start_date='2022-01-01',
            ret_delay=ret_delay
        )
