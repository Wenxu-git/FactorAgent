import os
from typing import List
from src.knowledge.interfaces import BaseEmbeddingModel, BaseVectorStore, Document

# A simple text splitter utility
def split_text(text: str, chunk_size: int = 256, chunk_overlap: int = 32) -> List[str]:
    # Placeholder for a more sophisticated splitter
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size - chunk_overlap)]

class ExpertRAG:
    """
    专家知识库
    """
    def __init__(self, embedding_model: BaseEmbeddingModel, vector_store: BaseVectorStore):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def load_and_index(self, directory_path: str):
        """加载并索引一个目录下的所有 .txt 文件"""
        print(f"Loading documents from {directory_path} into Expert KB...")

        docs_to_add = []

        for filename in os.listdir(directory_path):
            if filename.endswith(".txt"):
                filepath = os.path.join(directory_path, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                    chunks = split_text(content)
                    for i, chunk in enumerate(chunks):
                        metadata = {
                            "source": filename,
                            "chunk_id": i,
                            "category": "Default", # TODO: In real use, metadata would be richer
                            "keywords": ""
                        }
                        docs_to_add.append(Document(page_content=chunk, metadata=metadata))
        
        if not docs_to_add:
            print("No documents found to add.")
            return
        
        # 批量向量化和添加
        texts = [doc.page_content for doc in docs_to_add]
        embeddings = self.embedding_model.embed_documents(texts)

        # Manually add embeddings to ChromaDB through our adapter
        # This is a bit of a workaround for Chroma's API design in our modular setup.
        self.vector_store.collection.add(
            ids=[f"expert_{i}" for i in range(len(texts))],
            embeddings=embeddings,
            documents=[doc.page_content for doc in docs_to_add],
            metadatas=[doc.metadata for doc in docs_to_add]
        )
        print(f"Successfully indexed {len(docs_to_add)} chunks.")

    def retrieve(self, query: str, k: int = 3) -> List[Document]:
        """核心检索方法"""
        query_embedding = self.embedding_model.embed_query(query)
        return self.vector_store.search(query_embedding, k)
