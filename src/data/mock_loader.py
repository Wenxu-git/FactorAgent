import pandas as pd
import numpy as np
from .schema import FieldRegistry

class MockDataLoader:
    @staticmethod
    def get_mock_data(n_stocks=10, n_days=50):
        dates = pd.date_range('2023-01-01', periods=n_days)
        cols = [f"s_{i:02d}" for i in range(n_stocks)]
        data = {}
        
        # 基础价格
        base = pd.DataFrame(np.random.rand(n_days, n_stocks)*100, index=dates, columns=cols)
        
        # 动态填充所有注册字段
        for name in FieldRegistry.get_all_names():
            if name == 'volume':
                data[name] = pd.DataFrame(np.random.randint(100,1000, (n_days,n_stocks)), index=dates, columns=cols)
            else:
                data[name] = base * (1 + np.random.normal(0, 0.01, (n_days,n_stocks)))
        
        return data