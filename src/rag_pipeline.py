from typing import List
from pathlib import Path

from src.document_processor import DocumentChunk, FinancialDocumentProcessor
from src.retriever import HybridRetriever
from src.llm_client import LLMClient


class FinRAGPipeline:
    """
    全局RAG编排流水线
    整合：文档解析 → 混合检索 → LLM生成回答
    统一入口、工程化封装、可复用索引
    """
    def __init__(self):
        # 初始化三大核心组件
        self.processor = FinancialDocumentProcessor()
        self.retriever = HybridRetriever()
        self.llm = LLMClient()
        self.all_chunks: List[DocumentChunk] = []

    # 新增：加载测试数据（我们之前用的财报数据）
    def load_test_data(self):
        self.all_chunks = [
            DocumentChunk("test01", "财报", 1, "text", "2023年公司净利润为100亿元，同比增长20%"),
            DocumentChunk("test02", "财报", 2, "table", "| 年份 | 净利润 | 同比 |\n| ---- | ---- | ---- |\n| 2023 | 100亿 | 20% |"),
            DocumentChunk("test03", "财报", 3, "text", "主营电力生产，营收来自华南")
        ]
        print("✅ 测试财报数据加载完成")

    def load_pdf(self, pdf_path: str | Path) -> None:
        chunks = self.processor.process_pdf(str(pdf_path))
        self.all_chunks.extend(chunks)
        print(f"✅ 已加载PDF：{Path(pdf_path).name}，新增 {len(chunks)} 个文档块")

    def build_knowledge_base(self) -> None:
        if not self.all_chunks:
            raise ValueError("请先调用 load_pdf 或 load_test_data 加载数据")
        self.retriever.build_index(self.all_chunks)
        print(f"✅ 知识库构建完成，总计 {len(self.all_chunks)} 个文档块")

    def chat(self, question: str, top_k: int = 2) -> str:
        # 1. 混合检索
        retrieve_results = self.retriever.hybrid_search(question)
        # 2. 生成答案
        answer = self.llm.generate_answer(question, retrieve_results)
        return answer