import json
import os
from pathlib import Path

# ===================== 【最终正确路径】=====================
# 你的真实数据路径：FinQA/dataset/
RAW_DATA_DIR = "/225040052/FinVision/data/FinQA/dataset"
# 预处理后输出路径
OUTPUT_DIR = "/225040052/FinVision/data/finqa_processed"
# ==========================================================

# 创建输出文件夹
os.makedirs(OUTPUT_DIR, exist_ok=True)

def process_finqa_sample(sample):
    """预处理单条 FinQA 数据"""
    # 1. 合并文本（前文本+后文本）
    pre_text = " ".join(sample.get("pre_text", []))
    post_text = " ".join(sample.get("post_text", []))
    
    # 2. 把表格转成可读文本（适配你的 RAG 检索）
    table = sample.get("table", [])
    table_text = ""
    if table:
        header = table[0]
        for row in table[1:]:
            table_text += f"行数据：{dict(zip(header, row))}\n"
    
    # 3. 完整上下文（文本+表格）
    full_context = f"文本内容：{pre_text} {post_text}\n表格数据：{table_text}"
    
    # 4. 提取核心 QA 信息
    question = sample["qa"]["question"]
    answer = sample["qa"]["exe_ans"]  # 标准答案
    program = sample["qa"]["program"] # 推理公式（用于评估）
    
    return {
        "context": full_context,
        "question": question,
        "answer": answer,
        "reason_program": program
    }

def process_split(split_name):
    """处理训练/验证/测试集"""
    input_path = os.path.join(RAW_DATA_DIR, f"{split_name}.json")
    output_path = os.path.join(OUTPUT_DIR, f"{split_name}_processed.json")
    
    # 读取原始数据
    with open(input_path, "r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    
    # 预处理
    processed = []
    for s in raw_samples:
        processed.append(process_finqa_sample(s))
    
    # 保存
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False, indent=2)
    
    print(f"✅ {split_name} 处理完成：{len(processed)} 条样本 → {output_path}")

# 主函数：处理所有数据集
if __name__ == "__main__":
    print("开始预处理 FinQA 数据集...\n")
    for split in ["train", "dev", "test"]:
        process_split(split)
    print("\n🎉 全部预处理完成！")
