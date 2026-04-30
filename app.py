import gradio as gr
from src.multi_turn_chat import MultiTurnChat

# 初始化多轮对话机器人
chat_bot = MultiTurnChat()
# 预加载测试财报知识库
chat_bot.load_test_base()

# 网页聊天核心函数
def chat_response(message, chat_history):
    # 获取AI回答
    answer = chat_bot.chat(message)
    # 更新网页对话记录
    chat_history.append((message, answer))
    return "", chat_history

# 清空对话历史
def clear_all():
    chat_bot.clear_history()
    return []

# 构建Web界面
with gr.Blocks(title="财报智能问答系统") as demo:
    gr.Markdown("# 🏦 企业财报智能问答助手")
    gr.Markdown("基于RAG + 大模型开发，支持多轮对话、上下文追问")
    
    # 聊天窗口
    chatbot = gr.Chatbot(height=500)
    # 输入框
    msg = gr.Textbox(label="输入你的问题", placeholder="例如：2023年净利润是多少？")
    # 按钮
    with gr.Row():
        submit_btn = gr.Button("发送问题", variant="primary")
        clear_btn = gr.Button("清空对话")

    # 绑定交互事件
    submit_btn.click(chat_response, inputs=[msg, chatbot], outputs=[msg, chatbot])
    msg.submit(chat_response, inputs=[msg, chatbot], outputs=[msg, chatbot])
    clear_btn.click(clear_all, outputs=[chatbot])

# 启动服务
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)