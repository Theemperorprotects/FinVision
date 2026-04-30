from src.evaluate import RAGEvaluator

if __name__ == "__main__":
    print("===== 开始 RAG 系统量化评估 =====")
    evaluator = RAGEvaluator()
    res = evaluator.run_all_eval()

    print("\n📊 评估指标结果：")
    print(f"检索 Hit@1：{res['Hit@1'] * 100:.1f}%")
    print(f"检索 Hit@3：{res['Hit@3'] * 100:.1f}%")
    print(f"问答准确率：{res['QA_Accuracy'] * 100:.1f}%")

    print("\n✅ 评估完成，指标可直接写入简历！")