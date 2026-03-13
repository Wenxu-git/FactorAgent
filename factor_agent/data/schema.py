from dataclasses import dataclass
from typing import Dict, List

@dataclass
class DataField:
    name: str; dtype: str; desc: str

class FieldRegistry:
    _fields: Dict[str, DataField] = {}

    @classmethod
    def register(cls, name, dtype, desc):
        cls._fields[name] = DataField(name, dtype, desc)

    @classmethod
    def get_all_names(cls) -> List[str]:
        return list(cls._fields.keys())
    
    @classmethod
    def get_prompt_docs(cls) -> str:
        """生成给LLM看的字段说明文档"""
        lines = ["--- 可以使用的数据字段 ---"]
        for name, field in cls._fields.items():
            lines.append(f"- `{name}`: {field.desc}")
        return "\n".join(lines)

# 初始化标准字段
# for f in ['open', 'high', 'low', 'close', 'vwap', 'volume']:
#     FieldRegistry.register(f, 'float64', 'Market Data')

for f in ['open', 'high', 'low', 'close', 'vwap', 'volume', 'amount', 'turnover']:
    FieldRegistry.register(f, 'float64', 'Market Data')
