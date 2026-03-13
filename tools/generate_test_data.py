# tools/generate_test_data.py
import sys
import os
import pandas as pd
import numpy as np
import yaml

# 将项目根目录加入 python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"📁 已创建目录: {path}")

def generate_expert_docs(base_path):
    """生成模拟的专家研报 (TXT)"""
    ensure_dir(base_path)
    
    doc1_content = """
    【因子挖掘逻辑：反转类】
    在A股市场中，短期反转效应显著。
    逻辑：过去N天跌幅较大的股票，未来短期内反弹概率较高。
    常用算子：ts_rank(close, 20)。
    注意：为了剔除流动性风险，通常需要过滤掉成交量极低的股票。
    公式建议：-1 * ts_rank(close, 10)
    """
    
    doc2_content = """
    【因子挖掘逻辑：波动率类】
    低波动率异象（Low Volatility Anomaly）。
    逻辑：波动率较低的股票，长期来看具有更高的夏普比率。
    常用算子：ts_std(close, 20)。
    建议操作：对波动率因子取倒数，或者乘以 -1，以构建做多低波动的组合。
    量纲处理：建议使用 ts_rank 或 cs_rank 对波动率进行标准化。
    """
    
    with open(os.path.join(base_path, "reversal_strategy.txt"), "w", encoding="utf-8") as f:
        f.write(doc1_content)
        
    with open(os.path.join(base_path, "low_vol_strategy.txt"), "w", encoding="utf-8") as f:
        f.write(doc2_content)
        
    print(f"✅ 已生成 2 篇模拟研报至: {base_path}")

def generate_factor_edit_docs(base_path):
    """生成模拟的因子修改知识 (TXT)"""
    ensure_dir(base_path)

    doc1_content = """
    【修改策略：提升IC信号强度】
    如果IC绝对值偏低，优先检查因子是否缺少横截面可比性。
    常见改造：
    1) 对原始信号加入 cs_rank 或 zscore，降低量纲影响。
    2) 对高噪音时序算子增加平滑，例如 ts_mean(signal, 5) 或 ts_rank(signal, 10)。
    3) 对反转类信号增加成交量过滤，避免极端流动性样本。
    """

    doc2_content = """
    【修改策略：控制换手与稳定性】
    如果换手率过高或RankIC衰减过快，说明因子过于短周期。
    常见改造：
    1) 拉长时间窗口，例如把 ts_rank(x, 5) 调整为 ts_rank(x, 20)。
    2) 降低差分阶数，避免过度追踪短期扰动。
    3) 对最终因子做缓和处理，例如 ts_mean(alpha, 3) 或与低频信号做线性组合。
    """

    with open(os.path.join(base_path, "ic_strengthening.txt"), "w", encoding="utf-8") as f:
        f.write(doc1_content)

    with open(os.path.join(base_path, "turnover_control.txt"), "w", encoding="utf-8") as f:
        f.write(doc2_content)

    print(f"✅ 已生成 2 篇因子修改知识文档至: {base_path}")

def generate_stock_data(file_path):
    """生成模拟的股票回测数据 (CSV)"""
    # 如果文件已存在，跳过
    if os.path.exists(file_path):
        print(f"⚠️ 数据文件已存在，跳过生成: {file_path}")
        return

    print("⏳ 正在生成模拟股票行情数据 (可能需要几秒钟)...")
    
    # 参数设置
    n_stocks = 50    # 50只股票
    n_days = 200     # 200天数据
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='D')
    instruments = [f"s_{i:03d}" for i in range(n_stocks)]
    
    data = []
    
    # 模拟随机游走价格
    for inst in instruments:
        # 初始价格 10 ~ 100
        price = np.random.uniform(10, 100)
        # 模拟每天的涨跌
        for date in dates:
            change = np.random.normal(0, 0.02) # 2% 波动
            price = price * (1 + change)
            price = max(0.1, price) # 价格不能为负
            
            # 构造 OHLCV
            close = price
            open_ = close * (1 + np.random.normal(0, 0.005))
            high = max(open_, close) * (1 + abs(np.random.normal(0, 0.01)))
            low = min(open_, close) * (1 - abs(np.random.normal(0, 0.01)))
            volume = np.random.randint(1000, 50000) * 100.0
            amount = volume * close # 简化的成交额
            vwap = close # 简化
            cap = close * 1000000 # 简化市值
            
            data.append({
                "instrument": inst,
                "date": date,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "amount": amount,
                "vwap": vwap,
                "cap": cap,
                "turnover": np.random.uniform(0.01, 0.05) # 换手率
            })
            
    df = pd.DataFrame(data)
    
    # 确保目录存在
    ensure_dir(os.path.dirname(file_path))
    
    # 保存 CSV
    df.to_csv(file_path, index=False)
    print(f"✅ 已生成模拟行情数据: {file_path} (行数: {len(df)})")

def update_config_paths():
    """读取 settings.yaml 并获取路径配置"""
    try:
        with open("config/settings.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            return cfg['paths']
    except Exception as e:
        print(f"❌ 无法读取配置文件，使用默认路径。错误: {e}")
        return {
            "expert_docs"       : "data/expert_docs",
            "factor_edit_docs"  : "data/factor_edit_docs",
            "stock_data"        : "data/stock_data.csv"
        }

if __name__ == "__main__":
    paths = update_config_paths()
    
    # 1. 生成研报
    generate_expert_docs(paths['expert_docs'])
    generate_factor_edit_docs(paths['factor_edit_docs'])
    
    # 2. 生成行情
    # 注意：settings.yaml 里可能配置的是 .parquet，这里我们生成 .csv
    # 如果您的代码优先读取 parquet，请手动修改 settings.yaml 指向这个 csv
    data_path = paths['stock_data']
    if data_path.endswith('.parquet'):
        data_path = data_path.replace('.parquet', '.csv')
        print(f"ℹ️ 注意: 将生成 CSV 文件 {data_path}，请确保 settings.yaml 指向此文件。")
        
    generate_stock_data(data_path)
    
    print("\n🎉 测试数据生成完毕！接下来请运行:")
    print("1. python tools/init_expert_kb.py  (构建知识库)")
    print("2. python tools/init_factor_edit_kb.py  (构建因子修改知识库)")
    print("3. python main.py --task '挖掘一个低波动率因子' (启动系统)")
