import sys
import pysqlite3
sys.modules["sqlite3"] = pysqlite3
sys.argv = ['']


import chromadb
from chromadb.config import Settings
from typing import List
from src.knowledge.interfaces import BaseVectorStore, Document

class ChromaAdapter(BaseVectorStore):
    """
    Chroma 向量数据库的适配器.
    """
    def __init__(self, path: str = "./chroma_db", collection_name: str = "default"):
        """
        path (str): ChromaDB 持久化存储路径.
        collection_name (str): 集合名称.
        """
        try:
            
            self.client = chromadb.PersistentClient(
                path=path,
                settings=Settings(
                    anonymized_telemetry=False
                    )
                    )
            self.collection = self.client.get_or_create_collection(name=collection_name)
        except Exception as e:
            print(f"Error initializing ChromaDB: {e}")
            raise

    def add_documents(self, documents: List[Document]):
        """
        添加文档到 Chroma.
        Chroma 需要 ids, embeddings, metadatas, documents (texts).
        """
        ids = [f"{self.collection.name}_{i + self.collection.count()}" for i in range(len(documents))]
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        # Chroma's add method handles embedding internally if no embeddings are provided,
        # but our design separates embedding from storage. We assume embeddings are pre-computed.
        # However, for simplicity here, let's pass an embedding_function.
        # In a real pipeline, we'd pass pre-computed vectors.
        # This part will be handled by the core logic classes.

        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )

    def search(self, query_embedding: List[float], k: int) -> List[Document]:
        """在 Chroma 中进行搜索"""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        # 解析 Chroma 的返回格式
        searched_docs = []
        if results['documents']:
            for i, text in enumerate(results['documents'][0]):
                metadata = results['metadatas'][0][i]
                searched_docs.append(Document(page_content=text, metadata=metadata))
        
        return searched_docs
