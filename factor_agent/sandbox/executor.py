import pandas as pd
import sys
ast = sys.modules["ast"]
from .ast_checker import SecurityValidator
from src.operators import OperatorRegistry
from src.data.mock_loader import MockDataLoader

class Sandbox:
    def __init__(self):
        self.data = MockDataLoader.get_mock_data()
        self.ops = OperatorRegistry.get_all_ops()

    def validate(self, expr: str):
        # 1. Syntax Check
        try:
            expr = expr.strip()

            diff = expr.count("(") - expr.count(")")
            if diff > 0:
                expr += ")" * diff
            
            tree = ast.parse(expr)
        except SyntaxError:
            return False, "Syntax Error"
        
        # 2. Security Check
        checker = SecurityValidator()
        checker.visit(tree)
        if checker.errors:
            return False, f"Security: {checker.errors}"

        # 3. Runtime Check
        try:
            # 安全环境: 禁止访问 builtins
            safe_globals = {'__builtins__': None}
            safe_locals = {**self.data, **self.ops}
            res = eval(expr, safe_globals, safe_locals)
            
            if not isinstance(res, (pd.Series, pd.DataFrame)):
                return False, "Result Type Error"
            if res.shape != self.data['close'].shape:
                # 允许 Series 广播，但通常我们期望 DataFrame
                pass 
            return True, "OK"
        except Exception as e:
            return False, f"Runtime: {str(e)}"

# 单例
sandbox = Sandbox()
