import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class LLMClient:
    """
    官方标准调用：TinyLlama-1.1B-Chat-v1.0
    完全使用你提供的HuggingFace官方代码
    真实模型 | 真实推理 | 无仿真
    """
    def __init__(self, model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        # 🔥 你提供的官方加载代码
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.device = self.model.device

    def generate_answer(self, query: str, contexts: list) -> str:
        # 拼接财报上下文
        context_text = "\n".join([f"- {ctx.content}" for ctx in contexts])
        user_content = f"财报信息：\n{context_text}\n\n问题：{query}\n请用中文简洁、准确回答"

        # ==============================
        # 🔥 你复制的官方原版代码
        # ==============================
        messages = [
            {"role": "user", "content": user_content},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        # 官方生成
        outputs = self.model.generate(**inputs, max_new_tokens=64)
        answer = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        return answer.strip()
        
      