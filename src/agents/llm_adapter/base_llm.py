from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseLLM(ABC):
    """大语言模型的抽象基类"""
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """
        根据给定的 Prompt 生成文本.
        
        Args:
            prompt (str): 输入给模型的完整提示.
            **kwargs: 模型的特定参数 (如 temperature, max_tokens).
            
        Returns:
            str: 模型生成的文本响应.
        """
        pass

    @abstractmethod
    def generate_json(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """
        根据 Prompt 生成并解析 JSON 对象.
        这是为了确保 Agent 的输出是结构化的.
        """
        pass