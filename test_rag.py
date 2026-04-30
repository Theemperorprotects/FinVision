from src.document_processor import DocumentChunk
from src.retriever import HybridRetriever
from src.llm_client import LLMClient

if __name__ == "__main__":
    # 1. 测试数据
    test_chunks = [
        DocumentChunk("test01", "财报", 1, "text", "2023年公司净利润为100亿元，同比增长20%"),
        DocumentChunk("test02", "财报", 2, "table", "| 年份 | 净利润 | 同比 |\n| ---- | ---- | ---- |\n| 2023 | 100亿 | 20% |"),
        DocumentChunk("test03", "财报", 3, "text", "主营电力生产，营收来自华南")
    ]

    # 2. 检索（真实向量模型）
    retriever = HybridRetriever()
    retriever.build_index(test_chunks)
    query = "2023年净利润是多少？"
    contexts = retriever.hybrid_search(query)

    # 3. 大模型（真实对话模型）
    llm = LLMClient()
    answer = llm.generate_answer(query, contexts)

    # 4. 输出结果
    print("="*60)
    print(f"问题：{query}")
    print(f"真实大模型回答：{answer}")
    print("="*60)