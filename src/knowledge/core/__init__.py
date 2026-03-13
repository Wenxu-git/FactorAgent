import json
from datetime import datetime
from typing import List, Dict
from src.knowledge.interfaces import BaseEmbeddingModel, BaseVectorStore, Document

class ExperienceDB:
    """
    经验回放库
    """
    def __init__(self, embedding_model: BaseEmbeddingModel, vector_store: BaseVectorStore):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
    
    def _create_digest(self, intent: str, feedback: str, expression: str) -> str:
        """创建用于向量化的“经验摘要”"""
        return f"任务意图: {intent}\n关键反馈: {feedback}\n相关表达式: {expression}"
    
    def add_experience(self, intent: str, expression: str, metrics: Dict, feedback: str, outcome: str):
        """核心写入方法"""
        digest = self._create_digest(intent, feedback, expression)
        
        metadata = {
            "intent": intent,
            "expression": expression,
            "metrics": json.dumps(metrics), # Store dict as JSON string
            "feedback": feedback,
            "outcome": outcome, # "SUCCESS", "FAILURE", "PARTIAL_SUCCESS"
            "timestamp": datetime.utcnow().isoformat()
        }

        doc = Document(page_content=digest, metadata=metadata)
        
        # Add to vector store
        embedding = self.embedding_model.embed_documents([doc.page_content])
        self.vector_store.collection.add(
            ids=[f"exp_{datetime.utcnow().timestamp()}"], # Unique ID
            embeddings=embedding,
            documents=[doc.page_content],
            metadatas=[doc.metadata]
        )
        print(f"Experience with outcome '{outcome}' added.")
    
    def search_similar_experiences(self, intent: str, k: int = 3) -> List[Document]:
        """核心读取方法, 只根据意图搜索"""
        query_embedding = self.embedding_model.embed_query(intent)
        return self.vector_store.search(query_embedding, k)