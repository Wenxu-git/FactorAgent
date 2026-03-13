import inspect

class OperatorRegistry:
    _registry = {}
    _descriptions = {}

    @classmethod
    def register(cls, name, desc=""):
        def decorator(func):
            cls._registry[name] = func
            sig = str(inspect.signature(func))
            cls._descriptions[name] = f"`{name}{sig}`: {desc or func.__doc__ or 'No description'}"
            return func
        return decorator

    @classmethod
    def get_all_ops(cls):
        return cls._registry
    
    @classmethod
    def get_prompt_docs(cls) -> str:
        """生成给LLM看的算子说明文档"""
        lines = ["--- Available Operators ---"]
        lines.extend(cls._descriptions.values())
        return "\n".join(lines)