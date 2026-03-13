import os
import json
from openai import OpenAI
from typing import Dict, Any
from .base_llm import BaseLLM

class OpenAIAdapter(BaseLLM):
    """
    Adapter for OpenAI API, also compatible with Deepseek, Moonshot AI, etc.
    """
    def __init__(self, model_name: str, api_key: str, base_url: str = None):
        if not api_key:
            raise ValueError("API key is required for OpenAIAdapter.")
        
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name
    
    def generate(self, prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error during LLM generation: {e}")
            return f"Error: {e}"

    def generate_json(self, prompt: str, temperature: float = 0.1, max_tokens: int = 1024) -> Dict[str, Any]:
        # 确保 Prompt 中包含输出 JSON 的指令
        json_prompt = prompt + "\n\n请`严格按照 JSON 格式输出，不要包含任何额外的解释或代码块标记。"
        
        for _ in range(3): # 重试3次以确保能解析出 JSON
            raw_response = self.generate(json_prompt, temperature=temperature, max_tokens=max_tokens)
            try:
                # 清理可能的 ```json ... ``` 标记
                if "```json" in raw_response:
                    raw_response = raw_response.split("```json\n")[1].split("```")[0]
                
                parsed_json = json.loads(raw_response)
                return parsed_json
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON, retrying. Response: {raw_response}")
                continue
        
        raise ValueError("Failed to generate valid JSON after multiple retries.")