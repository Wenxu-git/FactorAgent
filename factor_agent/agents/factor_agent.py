import json
import ast
import numpy as np
from .llm_adapter.base_llm import BaseLLM
from . import prompts
from src.sandbox.executor import sandbox
from src.data.schema import FieldRegistry
from src.operators import OperatorRegistry

MAX_EVOLVE_ROUND = 5

class FactorAgent:
    def __init__(self, llm: BaseLLM, temperature: float = 0.5, max_tokens: int = 512):
        self.llm = llm
        self.temperature = temperature
        self.max_tokens = max_tokens
        # 构建包含规则的系统 Prompt （限定字段和算子）
        self.system_prompt = prompts.FACTOR_AGENT_SYSTEM_PROMPT.format(
            available_fields=FieldRegistry.get_prompt_docs(),
            available_operators=OperatorRegistry.get_prompt_docs()
        )

    def _generate_and_validate(self, task_prompt: str) -> dict:
        """
        内部循环：生成表达式并调用沙箱验证
        """
        current_prompt = self.system_prompt + "\n\n" + task_prompt
        last_error = "Unknown"
        last_expression = ""
        for i in range(MAX_EVOLVE_ROUND):
            response_json = self.llm.generate_json(prompt=current_prompt, temperature=self.temperature, max_tokens=self.max_tokens)
            
            if "expression" not in response_json:
                last_error = "输出的 JSON 中缺少 'expression' 键"
                current_prompt += "\n\n错误：输出的 JSON 中缺少 'expression' 键，请修正。"
                continue
            
            expression = self._normalize_expression(response_json["expression"])
            response_json["expression"] = expression
            last_expression = expression

            is_syntax_valid, syntax_msg = self._validate_expression_syntax(expression)
            if not is_syntax_valid:
                last_error = syntax_msg
                corr_prompt = prompts.SELF_CORRECTION_PROMPT.format(
                    expression=expression,
                    error_message=f"Syntax: {syntax_msg}"
                )
                current_prompt = self.system_prompt + "\n\n" + corr_prompt
                continue

            # 调用sandbox对表达式进行验证
            is_valid, msg = sandbox.validate(expression)

            if is_valid:
                return response_json
            else:
                last_error = msg
                print(f"Sandbox validation failed: {msg}. Starting self-correction...")
                corr_prompt = prompts.SELF_CORRECTION_PROMPT.format(
                    expression=expression,
                    error_message=msg
                )
                current_prompt = self.system_prompt + "\n\n" + corr_prompt
        raise ValueError(
            f"FactorAgent failed to generate a valid expression after {MAX_EVOLVE_ROUND} retries. "
            f"Last error: {last_error}; Last expression: {last_expression}"
        )

    @staticmethod
    def _normalize_expression(expression: str) -> str:
        """清洗模型输出，避免 markdown 包裹或换行导致解析失败"""
        if not isinstance(expression, str):
            return str(expression)

        expr = expression.strip()
        expr = expr.replace("```python", "").replace("```", "").strip()
        if expr.startswith("`") and expr.endswith("`"):
            expr = expr[1:-1].strip()
        expr = " ".join(expr.split())
        return expr

    @staticmethod
    def _validate_expression_syntax(expression: str) -> tuple[bool, str]:
        if not expression:
            return False, "Empty expression"
        try:
            ast.parse(expression, mode='eval')
            return True, "OK"
        except SyntaxError as e:
            return False, f"{e.msg} (line {e.lineno}, col {e.offset})"

    def generate_initial_factor(self, user_intent: str, expert_knowledge: str, 
                                positive_examples: str, negative_warnings: str) -> dict:
        """T=0: 生成初始因子表达式"""
        task_prompt = prompts.INITIAL_GENERATION_PROMPT.format(
            user_intent=user_intent,
            expert_knowledge=expert_knowledge or "无",
            positive_examples=positive_examples or "无",
            negative_warnings=negative_warnings or "无"
        )
        return self._generate_and_validate(task_prompt) # _generate_and_validate 内部会处理 system_prompt

    def iterate_factor(self, user_intent: str, previous_expression: str, 
                       metrics_report: dict, evaluator_feedback: str) -> dict:
        """T>0: 根据反馈迭代因子"""

        def convert_numpy(obj):
            if isinstance(obj, np.generic):
                return obj.item()
            raise TypeError
        
        task_prompt = prompts.ITERATION_PROMPT.format(
            user_intent=user_intent,
            previous_expression=previous_expression,
            metrics_report=json.dumps(metrics_report, indent=2, default=convert_numpy),
            evaluator_feedback=evaluator_feedback
        )
        return self._generate_and_validate(task_prompt)
