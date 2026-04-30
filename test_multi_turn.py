from src.multi_turn_chat import MultiTurnChat

if __name__ == "__main__":
    chat_bot = MultiTurnChat()
    # 加载测试知识库
    chat_bot.load_test_base()

    print("===== 第一轮提问 =====")
    q1 = "2023年净利润是多少？"
    a1 = chat_bot.chat(q1)
    print(f"问题：{q1}")
    print(f"回答：{a1}\n")

    print("===== 第二轮追问（关联上文） =====")
    q2 = "同比增长多少？"
    a2 = chat_bot.chat(q2)
    print(f"问题：{q2}")
    print(f"回答：{a2}\n")

    print("===== 第三轮追问 =====")
    q3 = "公司主营业务是什么？"
    a3 = chat_bot.chat(q3)
    print(f"问题：{q3}")
    print(f"回答：{a3}")