
import time,json,re,copy,os,sys
from   dai import DataSource
from openai import OpenAI
from typing import Dict, Any, List, Tuple
from .base_llm import BaseLLM



def extract_content_and_reasoning(response_str: str) -> List[Dict[str, Any]]:
    chunks = []
    for line in response_str.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data in ("[DONE]",):
            break

        try:
            chunks.append(json.loads(data))
        except json.JSONDecodeError:
            continue
    
    content, reasoning, usage_token, finish_reason = [],[],{},None

    for chunk in chunks:
        choice = (chunk.get('choices') or [{}])[0]
        delta = choice.get('delta') or {}

        if (con := delta.get("content")): content.append(con)
        if (rc := delta.get("reasoning_content")): reasoning.append(rc)
        if (u := chunk.get("usage")): usage_token = u
        
    return "".join(content), "".join(reasoning), usage_token


def extract_json_text(response_str: str) -> Dict[str, Any]:

    content, reasoning, usage_token = extract_content_and_reasoning(response_str)

    content_text = content.strip() if content.strip() else reasoning.strip()
    if not content_text:
        raise ValueError(f"Empty output. usage={usage_token}")

    s, e = content_text.strip().find("{"), content_text.rfind("}")
    if s == -1 or e == -1 or e <= s:
        return 

    json_text = json.loads(content_text[s:e+1])

    return json_text


class OpenAIAdapter(BaseLLM):
    """
    Adapter for OpenAI API, also compatible with Deepseek, Moonshot AI, etc.
    """
    def __init__(self, model_name: str, api_key: str, base_url: str = None):
        if not api_key:
            raise ValueError("API key is required for OpenAIAdapter.")
        
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name
    
    def generate(self, prompt: str, temperature: float = 0.1, max_tokens: int = 4096) -> str:
        # print(prompt)
        try:
            response = self.client.chat.completions.create(
                model = self.model_name,
                messages = [{"role": "user", "content": prompt}],
                temperature=temperature,
                max_completion_tokens=max_tokens
                )

            response_json = extract_json_text(response)

            return json.dumps(response_json, ensure_ascii=False)

        except Exception as e:
            print(f"Error during LLM generation: {e}")
            return f"Error: {e}"

    def generate_json(self, prompt: str, temperature: float = 0.1, max_tokens: int = 4096) -> Dict[str, Any]:

        # 确保 Prompt 中包含输出 JSON 的指令
        json_prompt = prompt + "\n\n请严格按照 JSON 格式输出，不要包含任何额外的解释或代码块标记。"
        
        for _ in range(3): # 重试3次以确保能解析出 JSON
            raw_response = self.generate(json_prompt, temperature=temperature, max_tokens=max_tokens)
            try:
                # 清理可能的 ```json ... ``` 标记
                if "```json" in raw_response:
                    raw_response = raw_response.split("```json\n")[1].split("```")[0]
                
                parsed_json = json.loads(raw_response)
                return parsed_json
            except Exception as e:
                print(f"Warning: Failed to parse/validate, retrying. type={type(e).__name__}, err={e}, response={raw_response}")
                continue
        
        raise ValueError("Failed to generate valid JSON after multiple retries.")
