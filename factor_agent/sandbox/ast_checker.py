import sys
ast = sys.modules["ast"]
from src.operators import OperatorRegistry
from src.data.schema import FieldRegistry

class SecurityValidator(ast.NodeVisitor):
    def __init__(self):
        self.whitelist = set(OperatorRegistry.get_all_ops().keys())
        self.fields = set(FieldRegistry.get_all_names())
        self.errors = []

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name):
            if node.func.id not in self.whitelist:
                self.errors.append(f"Forbidden func: {node.func.id}")
            # TODO： 可以在这里添加对参数的进一步检查，如对于ts_mean要求窗口为整数（防止泄露未来数据）
        self.generic_visit(node)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            if node.id not in self.fields and node.id not in self.whitelist:
                self.errors.append(f"Unknown var: {node.id}")
        self.generic_visit(node)
