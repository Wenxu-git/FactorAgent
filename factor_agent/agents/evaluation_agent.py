import json
import numpy as np
from .llm_adapter.base_llm import BaseLLM
from . import prompts
from src.operators import OperatorRegistry

class EvaluationAgent:
    def __init__(self, llm: BaseLLM, temperature: float = 0.5, max_tokens: int = 512):
        self.llm = llm
        self.temperature = temperature
        self.max_tokens = max_tokens

    def evaluate(
        self,
        user_intent: str,
        expression: str,
        metrics_report: dict,
        factor_edit_knowledge: str = ""
    ) -> dict:
        """
        对因子进行评估并返回结构化的反馈.
        """

        def convert_numpy(obj):
            if isinstance(obj, np.generic):
                return obj.item()
            raise TypeError

        prompt = prompts.EVALUATION_AGENT_SYSTEM_PROMPT + prompts.EVALUATION_PROMPT.format(
            user_intent=user_intent,
            expression=expression,
            metrics_report=json.dumps(metrics_report, indent=2, default=convert_numpy),
            available_operators=OperatorRegistry.get_prompt_docs(),
            factor_edit_knowledge=factor_edit_knowledge or "无"
        )
        
        return self.llm.generate_json(prompt, temperature=self.temperature, max_tokens=self.max_tokens)
