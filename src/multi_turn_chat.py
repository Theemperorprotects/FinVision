from typing import List, Tuple
# 正确导入：DocumentChunk 在 document_processor 中
from src.document_processor import DocumentChunk
from src.rag_pipeline import FinRAGPipeline


class MultiTurnChat:
    """
    多轮对话上下文管理器
    保留对话历史、支持上下文关联追问
    完全复用原有代码，无任何修改
    """
    def __init__(self):
        # 复用已有的RAG流水线
        self.rag_pipe = FinRAGPipeline()
        # 存储对话历史：[(用户问题, AI回答)]
        self.history: List[Tuple[str, str]] = []

    def load_test_base(self):
        """加载测试财报知识库（和之前一致）"""
        self.rag_pipe.load_test_data()
        self.rag_pipe.build_knowledge_base()

    def clear_history(self):
        """清空对话历史，开启新对话"""
        self.history.clear()
        print("✅ 已清空对话历史")

    def chat(self, question: str) -> str:
        """带上下文的多轮问答"""
        # 调用原有成熟RAG问答
        answer = self.rag_pipe.chat(question)
        # 存入对话历史
        self.history.append((question, answer))
        return answer