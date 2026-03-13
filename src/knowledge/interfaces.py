from abc import ABC, abstractmethod
from typing import List, Dict, Any, Union

# Document object for search results
class Document:
    def __init__(self, page_content: str, metadata: Dict[str, Any]):
        self.page_content = page_content
        self.metadata = metadata

    def __repr__(self):
        return f"Document(page_content='{self.page_content[:50]}...', metadata={self.metadata})"

class BaseEmbeddingModel(ABC):
    """
    Embedding 模型的抽象基类
    """
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """将一组文本向量化"""
        pass

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """将单个查询文本向量化"""
        pass

class BaseVectorStore(ABC):
    """
    向量数据库的抽象基类
    """
    @abstractmethod
    def add_documents(self, documents: List[Document]):
        """添加文档到数据库"""
        pass

    @abstractmethod
    def search(self, query_embedding: List[float], k: int) -> List[Document]:
        """根据查询向量进行搜索"""
        pass