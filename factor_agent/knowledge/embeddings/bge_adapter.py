from typing import List
from sentence_transformers import SentenceTransformer
from src.knowledge.interfaces import BaseEmbeddingModel

class BGEAdapter(BaseEmbeddingModel):
    """
    BGE (BAAI General Embedding) 模型的适配器.
    使用 sentence-transformers 库加载.
    """
    def __init__(self, model_name: str = 'BAAI/bge-small-zh-v1.5', device: str = 'cpu'):
        """
        Args:
            model_name (str): Hugging Face 上的模型名称.
            device (str): 'cpu' 或 'cuda'.
        """
        try:
            self.model = SentenceTransformer(model_name, device=device)
        except Exception as e:
            print(f"Error loading BGE model: {e}")
            raise

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量将文档向量化"""
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        """将单个查询文本向量化"""
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()