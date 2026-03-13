"""
Orchestrator module to manage the overall workflow of the Factor Generation Agent.
First created on 20260213 by KerasW.
"""
import json
import ast
import traceback
import numpy as np
import traceback
import numpy as np

from src.utils.config_loader import load_config
from src.utils.logger import setup_logger

# Module 1 & 3 (Backtest & Infrastructure)
# from src.backtest.adapter import BacktestAdapter
from src.backtest_jsm.adapter import BacktestAdapter

# Module 2 (Knowledge)
from src.knowledge.embeddings.bge_adapter import BGEAdapter
from src.knowledge.vector_stores.chroma_adapter import ChromaAdapter
from src.knowledge.core.expert_rag import ExpertRAG
from src.knowledge.core.experience_db import ExperienceDB

# Module 4 (Agents)
from src.agents.llm_adapter.openai_adapter import OpenAIAdapter
from src.agents.factor_agent import FactorAgent
from src.agents.evaluation_agent import EvaluationAgent

class Orchestrator:
    def __init__(self, config_path: str = "config/settings.yaml"):
        # 1. 加载配置
        self.cfg = load_config(config_path)

        # 2. 初始化日志
        self.logger, self.factor_logger = setup_logger(self.cfg['paths']['logs'])
        self.logger.info(["Orchestrator", "init", "Initializing Alpha Mining System..."])

        # 3. 初始化 LLM
        # with open("config/deepseek_chat_api_key.txt", "r") as f:
        #     api_key = f.read().strip()
        
        self.llm = OpenAIAdapter(
            model_name=self.cfg['llm']['model_name'],
            api_key=self.cfg['llm']['api_key'],
            # api_key=api_key,
            base_url=self.cfg['llm']['base_url']
        )
        self.logger.info(["Orchestrator", "init", "LLM Adapter initialized."])

        # 4. 初始化知识库
        embed_model = BGEAdapter(model_name=self.cfg['embedding']['model_name'], device=self.cfg['embedding']['device'])
        # 专家库
        expert_vs = ChromaAdapter(path=self.cfg['paths']['chroma_db'], collection_name="expert_kb")
        self.expert_rag = ExpertRAG(embed_model, expert_vs)
        # 因子修改知识库（EvaluationAgent）
        factor_edit_vs = ChromaAdapter(path=self.cfg['paths']['chroma_db'], collection_name="factor_edit_kb")
        self.factor_edit_rag = ExpertRAG(embed_model, factor_edit_vs)
        # 经验库
        experience_vs = ChromaAdapter(path=self.cfg['paths']['chroma_db'], collection_name="experience_kb")
        self.experience_db = ExperienceDB(embed_model, experience_vs)
        self.logger.info(["Orchestrator", "init", "Knowledge bases initialized."])

        # 5.初始化智能体
        self.factor_agent = FactorAgent(
            llm=self.llm, 
            temperature=self.cfg['llm']['temperature']['factor_agent'],
            max_tokens=self.cfg['llm']['max_tokens']['factor_agent']
        )
        self.eval_agent = EvaluationAgent(
            llm=self.llm,
            temperature=self.cfg['llm']['temperature']['evaluation_agent'],
            max_tokens=self.cfg['llm']['max_tokens']['evaluation_agent']
        )
        self.logger.info(["Orchestrator", "init", "Agents initialized."])

        # 6. 初始化回测引擎
        self.logger.info(["Orchestrator", "init", "Loading backtest data..."])
        self.backtester = BacktestAdapter(
            data_path=self.cfg['paths']['stock_data'],
            ret_delay=self.cfg['backtest']['ret_delay']
        )
        self.logger.info(["Orchestrator", "init", "Backtest engine initialized."])

    def run(self, user_intent: str):
        """
        执行一次完整的因子挖掘任务
        """
        self.logger.info("="*60)
        self.logger.info(["Orchestrator", "run", f"=== Starting New Task: {user_intent} ==="])

        # 1. 从专家库检索相关知识
        expert_docs = self.expert_rag.retrieve(user_intent, k=2)
        expert_str = "\n".join([d.page_content for d in expert_docs])
        self.logger.info(["Orchestrator", "run", f"Retrieved expert knowledge: {expert_str}"])

        exp_docs = self.experience_db.search_similar_experiences(user_intent, k=2)
        positive_examples, negative_warnings = [], []
        for doc in exp_docs:
            if doc.metadata.get('outcome') == 'SUCCESS':
                positive_examples.append(f"Expression: {doc.metadata['expression']}")
            else:
                negative_warnings.append(f"Feedback: {doc.metadata['feedback']}")
        pos_str = "\n".join(positive_examples)
        neg_str = "\n".join(negative_warnings)
        self.logger.info(["Orchestrator", "run", f"Retrieved experiences: positive:{pos_str}, negative:{neg_str}"])

        # 2. 生成/修改因子表达式
        current_expression = None
        current_metrics = {}
        current_feedback = ""
        max_rounds = self.cfg['strategy']['max_rounds']

        for round_idx in range(max_rounds):
            self.logger.info(["Orchestrator", "run", f"--- Round {round_idx} ---"])

            try:
                # A. 生成/修改因子
                if round_idx == 0 or not current_expression:
                    # T=0: 初始生成
                    self.logger.info(["Orchestrator", "run", "Generating initial factor..."])
                    try:
                        result = self.factor_agent.generate_initial_factor(
                            user_intent, expert_str, pos_str, neg_str
                        )
                    except Exception as e:
                        gen_err = f"Factor generation failed: {e}"
                        self.logger.error(["Orchestrator", "run", gen_err])
                        self._archive(
                            user_intent,
                            current_expression or "",
                            {"error": gen_err},
                            gen_err,
                            "FAILURE",
                            round_idx,
                            is_final=False
                        )
                        current_feedback = gen_err
                        continue
                else:
                    # T>0: 迭代修改
                    self.logger.info(["Orchestrator", "run", "Iterating factor based on feedback..."])
                    try:
                        result = self.factor_agent.iterate_factor(
                            user_intent, current_expression, current_metrics, current_feedback
                        )
                    except Exception as e:
                        gen_err = f"Factor iteration failed: {e}"
                        self.logger.error(["Orchestrator", "run", gen_err])
                        self._archive(
                            user_intent,
                            current_expression or "",
                            {"error": gen_err},
                            gen_err,
                            "FAILURE",
                            round_idx,
                            is_final=False
                        )
                        current_feedback = gen_err
                        continue

                if not isinstance(result, dict) or 'expression' not in result:
                    gen_err = f"Invalid factor result payload: {result}"
                    self.logger.error(["Orchestrator", "run", gen_err])
                    self._archive(
                        user_intent,
                        current_expression or "",
                        {"error": gen_err},
                        gen_err,
                        "FAILURE",
                        round_idx,
                        is_final=False
                    )
                    current_feedback = gen_err
                    continue

                current_expression = result['expression']
                self.logger.info(["Orchestrator", "run", f"Generated Expression: {current_expression}"])
                self.logger.info(["Orchestrator", "run", f"Generated Logic: {result.get('logic', 'No logic provided')}"])

                # 表达式语法兜底检查，避免明显错误进入回测层
                try:
                    ast.parse(current_expression, mode='eval')
                except SyntaxError as e:
                    metrics = {"error": f"Expression syntax error: {e.msg} (line {e.lineno}, col {e.offset})"}
                    self.logger.error(["Orchestrator", "run", f"Backtest error: {metrics}"])
                    self._archive(user_intent, current_expression, metrics,
                                  "Backtest Failed", "FAILURE", round_idx, is_final=False)
                    current_metrics = metrics
                    current_feedback = f"Error in backtest: {metrics['error']}"
                    continue

                # B. 运行回测
                self.logger.info(["Orchestrator", "run", "Running backtest..."])
                metrics = self.backtester.run_backtest(current_expression)

                if "error" in metrics:
                    self.logger.error(["Orchestrator", "run", f"Backtest error: {metrics}"])
                    # 记录失败经验并跳过评估
                    self._archive(user_intent, current_expression, metrics, 
                                  "Backtest Failed", "FAILURE", round_idx, is_final=False)
                    current_metrics = metrics # 让下一轮看到错误
                    current_feedback = f"Error in backtest: {metrics['error']}"
                    continue # 继续下一轮尝试修复

                current_metrics = metrics
                self.logger.info(["Orchestrator", "run", f"Backtest metrics: {metrics}"])

                # C. 评估结果并生成反馈
                self.logger.info(["Orchestrator", "run", "Evaluating results..."])
                factor_edit_knowledge = ""
                if self.factor_edit_rag.vector_store.collection.count() > 0:
                    factor_edit_docs = self.factor_edit_rag.retrieve(
                        "\n".join([
                            f"用户意图: {user_intent}",
                            f"当前表达式: {current_expression}",
                            f"回测指标: {json.dumps(metrics, default=self._convert_numpy, ensure_ascii=False)}"
                        ]),
                        k=3
                    )
                    factor_edit_knowledge = "\n".join([d.page_content for d in factor_edit_docs])
                self.logger.info(
                    [
                        "Orchestrator",
                        "run",
                        f"Retrieved factor-edit knowledge: {factor_edit_knowledge or 'No relevant docs.'}"
                    ]
                )
                eval_result = self.eval_agent.evaluate(
                    user_intent,
                    current_expression,
                    metrics,
                    factor_edit_knowledge=factor_edit_knowledge
                )
                current_feedback = eval_result['suggestions']
                self.logger.info(["Orchestrator", "run", f"Evaluation feedback: {current_feedback}"])

                # D. 判断是否达标 (Success Criteria)
                is_success = (
                    abs(metrics.get('ic', 0)) > self.cfg['strategy']['target_ic'] 
                    or metrics.get('ls_sharpe', 0) > self.cfg['strategy']['target_sharpe']
                    # and metrics.get('turnover', 1.0) < self.cfg['strategy']['max_turnover']
                )
                is_success = bool(is_success) # 确保是纯布尔值,避免 numpy.bool_ 导致的 JSON 序列化问题

                # E. 记录经验
                outcome = "SUCCESS" if is_success else "IN_PROGRESS"
                if round_idx == max_rounds - 1 and not is_success:
                    outcome = "FAILURE"
                self._archive(user_intent, current_expression, metrics, 
                        current_feedback, outcome, round_idx, is_final=is_success)
                
                # F. 如果成功则提前结束
                if is_success:
                    self.logger.info(["Orchestrator", "run", f"Task succeeded in round {round_idx}!"])
                    self.factor_logger.info(
                        [
                            "Orchestrator",
                            "run",
                            f"{user_intent},\n{current_expression},\n{json.dumps(metrics, default=self._convert_numpy)},\n{current_feedback}"
                        ]
                    )
                    return {
                        "status": "success",
                        "expression": current_expression,
                        "metrics": metrics,
                        "rounds": round_idx
                    }

            except Exception as e:
                self.logger.exception(["Orchestrator", "run", f"Critical Error in Round {round_idx}"])
                self.logger.error(["Orchestrator", "run", traceback.format_exc()])
                break
        
        self.logger.warning(["Orchestrator", "run", f"Max rounds({max_rounds}) reached without meeting all targets."])
        return {
            "status": "completed", # 虽然没达标，但是跑完了
            "expression": current_expression,
            "metrics": current_metrics,
            "rounds": max_rounds
        }
    
    def _archive(self, intent, expression, metrics, feedback, outcome, round_index, is_final=False):
        """辅助函数：调用 ExperienceDB"""
        try:
            self.experience_db.add_experience(
                intent=intent,
                expression=expression,
                metrics=metrics,
                feedback=feedback,
                outcome=outcome,
                round_index=round_index,
                is_final=is_final
            )
            self.logger.info(["Orchestrator", "_archive", f"Archived experience for round {round_index} (Outcome: {outcome})"])
        except Exception as e:
            self.logger.error(["Orchestrator", "_archive", f"Failed to archive experience: {e}"])
            self.logger.error(["Orchestrator", "_archive", traceback.format_exc()])

    @staticmethod
    def _convert_numpy(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError
