from src.rag_pipeline import FinRAGPipeline

if __name__ == "__main__":
    # 1. 初始化全局RAG流水线
    rag = FinRAGPipeline()

    # 2. 加载我们之前的测试财报数据（核心修复）
    rag.load_test_data()

    # 3. 构建检索知识库
    rag.build_knowledge_base()

    # 4. 执行问答
    q1 = "2023年净利润是多少？"
    ans1 = rag.chat(q1)
    
    print("=" * 60)
    print(f"问题：{q1}")
    print(f"回答：{ans1}")
    print("=" * 60)