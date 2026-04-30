from src.document_processor import DocumentChunk
from src.retriever import HybridRetriever

if __name__ == "__main__":
    # ==============================================
    # 步骤1：手动构造测试数据（模拟财报解析后的结果）
    # 不用真实PDF，直接用文本测试，保证代码能跑通
    # ==============================================
    test_chunks = [
        DocumentChunk(
            chunk_id="test_01",
            source="年报测试",
            page_num=1,
            chunk_type="text",
            content="2023年公司净利润为100亿元，同比增长20%"
        ),
        DocumentChunk(
            chunk_id="test_02",
            source="年报测试",
            page_num=2,
            chunk_type="table",
            content="| 年份 | 净利润 | 同比 |\n| ---- | ---- | ---- |\n| 2023 | 100亿 | 20% |"
        ),
        DocumentChunk(
            chunk_id="test_03",
            source="年报测试",
            page_num=3,
            chunk_type="text",
            content="公司主营业务为电力生产与销售，营收主要来自华南地区"
        )
    ]

    # ==============================================
    # 步骤2：初始化混合检索引擎
    # ==============================================
    retriever = HybridRetriever(topk=2)
    print("✅ 混合检索引擎初始化成功")

    # ==============================================
    # 步骤3：构建 BM25 + FAISS 双索引
    # ==============================================
    retriever.build_index(test_chunks)

    # ==============================================
    # 步骤4：测试混合检索（提问）
    # ==============================================
    query = "2023年净利润是多少？"
    results = retriever.hybrid_search(query)

    # ==============================================
    # 步骤5：打印检索结果
    # ==============================================
    print("\n" + "="*50)
    print(f"🔍 用户问题：{query}")
    print("="*50)
    for i, chunk in enumerate(results, 1):
        print(f"\n【第{i}条结果】")
        print(f"类型：{chunk.chunk_type}")
        print(f"内容：{chunk.content}")