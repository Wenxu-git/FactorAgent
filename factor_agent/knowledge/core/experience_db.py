# src/knowledge/core/experience_db.py
import json
import numpy as np
from datetime import datetime
from typing import List, Dict
from src.knowledge.interfaces import BaseEmbeddingModel, BaseVectorStore, Document
# from src.knowledge.interfaces import Document

class ExperienceDB:
    """经验回放库的实现"""
    def __init__(self, embedding_model: BaseEmbeddingModel, vector_store: BaseVectorStore):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def _create_digest(self, intent: str, feedback: str, expression: str) -> str:
        """创建用于向量化的“经验摘要”"""
        return f"任务意图: {intent}\n关键反馈: {feedback}\n相关表达式: {expression}"

    def add_experience(self, intent: str, expression: str, metrics: Dict, feedback: str, outcome: str,
                       round_index: int = 0, is_final: bool = False):
        """核心写入方法"""
        digest = self._create_digest(intent, feedback, expression)

        def _json_serializer(obj):
            # 处理 numpy 数据类型，确保所有内容都可 JSON 序列化
            if isinstance(obj, np.generic):
                return obj.item()
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            raise TypeError(f"{type(obj)} not serializable")

        def clean_metadata(obj):
            # 递归清洗 metadata 中的 numpy 数据类型，确保所有内容都可 JSON 序列化
            if isinstance(obj, dict):
                return {k: clean_metadata(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [clean_metadata(v) for v in obj]
            elif isinstance(obj, np.generic):
                return obj.item()
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj
        
        metadata = {
            "intent": intent,
            "expression": expression,
            "metrics": json.dumps(metrics, default=_json_serializer), # Store dict as JSON string
            "feedback": feedback,
            "outcome": outcome, # "SUCCESS", "FAILURE", "PARTIAL_SUCCESS"
            "round_index": round_index,
            "is_final": is_final,
            "timestamp": datetime.utcnow().isoformat(),
        }
        
        metadata = clean_metadata(metadata)
        doc = Document(page_content=digest, metadata=metadata)
        
        # Add to vector store
        embedding = self.embedding_model.embed_documents([doc.page_content])
        doc_id = f"exp_{datetime.utcnow().timestamp()}_r{round_index}"
        self.vector_store.collection.add(
            ids=[doc_id], # Unique ID
            embeddings=embedding,
            documents=[doc.page_content],
            metadatas=[doc.metadata]
        )
        print(f"Experience with outcome '{outcome}' added.")

    def search_similar_experiences(self, intent: str, k: int = 3) -> List[Document]:
        """核心读取方法, 只根据意图搜索"""
        query_embedding = self.embedding_model.embed_query(intent)
        return self.vector_store.search(query_embedding, k)