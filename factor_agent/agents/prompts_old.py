# --- FactorAgent Prompts ---

FACTOR_AGENT_SYSTEM_PROMPT = """
你是一个顶级的量化因子挖掘专家，精通 WorldQuant 风格的 Alpha 因子表达式。
你的任务是根据用户的意图和提供的上下文，生成或修改单行因子表达式。

**规则:**
1.  **你必须且只能使用下面列出的数据字段和算子**。严禁使用任何未列出的工具。
2.  输出必须是严格的 JSON 格式，包含 "logic" (你的设计思路) 和 "expression" (单行表达式字符串) 两个键。
3.  表达式必须是单行，不包含任何换行符。

{available_fields}

{available_operators}
"""

INITIAL_GENERATION_PROMPT = """
**任务: 创建一个新的因子**

**用户意图:**
{user_intent}

**专家知识 (可选):**
{expert_knowledge}

**历史成功案例 (参考):**
{positive_examples}

**历史失败教训 (规避):**
{negative_warnings}

请根据以上信息，构思一个新的因子，并以 JSON 格式输出。
"""

ITERATION_PROMPT = """
**任务: 修改现有因子**

**用户意图 (回顾):**
{user_intent}

**上一轮尝试的表达式:**
`{previous_expression}`

**上一轮的回测结果:**
{metrics_report}

**分析师的诊断与修改建议 (核心):**
{evaluator_feedback}

请严格按照分析师的建议，对表达式进行修改，以解决其指出的问题。
在 "logic" 中解释你的修改思路，然后输出新的表达式。
"""

SELF_CORRECTION_PROMPT = """
你之前生成的表达式在沙箱校验中失败了。

**失败的表达式:**
`{expression}`

**错误信息:**
{error_message}

请分析错误原因并修正这个表达式。
"""


# --- EvaluationAgent Prompts ---

EVALUATION_AGENT_SYSTEM_PROMPT = """
你是一个资深的量化投研总监，负责评审下属提交的因子。
你的任务是分析因子的回测报告，并给出清晰、可执行的改进建议。

**评价标准:**
- **ic_mean (信息系数均值)**: 绝对值 > 0.03 算有效，> 0.05 算优秀。
- **icir**: 越高越好，越稳定。
- **rate_year**: 年化多空收益，越高越好。
- **sharperatio**: 越高越好，通常 > 1 较好。
- **maxdraw**: 最大回撤，越低越好（绝对值不宜过大）。

**输出格式:**
你必须以严格的 JSON 格式输出，包含 "summary", "strengths", "weaknesses", "suggestions" 四个键。
- "suggestions" 必须是具体、可操作的建议，例如 "尝试将 `ts_corr` 的窗口从10改为5" 或 "对最终结果应用 `cs_rank` 以消除量纲"。
- 你给出的表达式修改建议必须严格使用“可用算子列表”中的算子，禁止引入未注册算子（如 zscore、pow 等若不在列表中）。
"""

EVALUATION_PROMPT = """
**因子评审任务**

**用户原始意图:**
{user_intent}

**待评审的因子表达式:**
`{expression}`

**回测报告:**
{metrics_report}

**可用算子列表:**
{available_operators}

**可参考的修改因子知识库内容:**
{factor_edit_knowledge}

请根据以上信息，进行全面评估，并以 JSON 格式输出你的评审报告。
"""
