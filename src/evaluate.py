from typing import List, Dict
from src.rag_pipeline import FinRAGPipeline


# 构造标准测试用例（基于我们已有的财报数据）
TEST_CASES = [
    {
        "question": "2023年公司净利润是多少？",
        "gold_answer": "2023年公司净利润为100亿元，同比增长20%",
        "keyword": "100亿元"
    },
    {
        "question": "同比增长比例是多少？",
        "gold_answer": "同比增长20%",
        "keyword": "20%"
    },
    {
        "question": "公司主营业务是什么？",
        "gold_answer": "主营电力生产，营收来自华南",
        "keyword": "电力生产"
    }
]


class RAGEvaluator:
    def __init__(self):
        # 复用已有的RAG流水线
        self.rag = FinRAGPipeline()
        self.rag.load_test_data()
        self.rag.build_knowledge_base()

    def eval_retrieval_hit(self, top_k: int = 3) -> float:
        """评估检索 Hit@K 命中率"""
        hit = 0
        total = len(TEST_CASES)

        for case in TEST_CASES:
            # 获取检索结果
            results = self.rag.retriever.hybrid_search(case["question"])
            # 取前top_k条内容
            top_contents = [item.content for item in results[:top_k]]
            # 判断标准答案关键词是否命中
            if any(case["keyword"] in content for content in top_contents):
                hit += 1

        hit_rate = hit / total
        return round(hit_rate, 3)

    def eval_qa_accuracy(self) -> float:
        """评估问答答案文本匹配准确率"""
        correct = 0
        total = len(TEST_CASES)

        for case in TEST_CASES:
            pred_ans = self.rag.chat(case["question"])
            # 简单包含匹配
            if case["keyword"] in pred_ans:
                correct += 1

        acc = correct / total
        return round(acc, 3)

    def run_all_eval(self) -> Dict:
        """一次性运行全量评估"""
        hit1 = self.eval_retrieval_hit(top_k=1)
        hit3 = self.eval_retrieval_hit(top_k=3)
        qa_acc = self.eval_qa_accuracy()

        return {
            "Hit@1": hit1,
            "Hit@3": hit3,
            "QA_Accuracy": qa_acc
        }