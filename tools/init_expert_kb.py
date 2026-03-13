# tools/init_expert_kb.py
import os
import sys
import argparse

# 将项目根目录加入 python path，确保能导入 src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config_loader import load_config
from src.knowledge.embeddings.bge_adapter import BGEAdapter
from src.knowledge.vector_stores.chroma_adapter import ChromaAdapter
from src.knowledge.core.expert_rag import ExpertRAG

def build_knowledge_base():
    print("🚀 开始构建专家知识库...")
    
    # 1. 加载配置
    cfg = load_config("config/settings.yaml")
    docs_path = cfg['paths']['expert_docs']
    db_path = cfg['paths']['chroma_db']
    
    # 检查目录是否存在
    if not os.path.exists(docs_path):
        print(f"❌ 错误: 专家文档目录不存在: {docs_path}")
        print("请先运行 tools/generate_test_data.py 生成测试数据，或手动放入 .txt 文件。")
        return

    # 2. 初始化组件
    print(f"正在加载 Embedding 模型: {cfg['embedding']['model_name']} ...")
    embed_model = BGEAdapter(
        model_name=cfg['embedding']['model_name'],
        device=cfg['embedding']['device']
    )
    
    print(f"正在连接向量数据库: {db_path} ...")
    vector_store = ChromaAdapter(
        path=db_path,
        collection_name="expert_kb" # 对应 ExpertRAG 使用的 collection
    )
    
    rag_system = ExpertRAG(embed_model, vector_store)
    
    # 3. 执行索引
    # ExpertRAG.load_and_index 会自动读取目录下的 txt 文件并切分
    try:
        rag_system.load_and_index(docs_path)
        print("✅ 专家知识库构建完成！")
        
        # 简单验证
        count = vector_store.collection.count()
        print(f"📊 当前知识库包含 {count} 个知识片段。")
        
    except Exception as e:
        print(f"❌ 构建过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    build_knowledge_base()