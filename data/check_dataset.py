import json

# 加载测试集（检查这个就行）
path = "/225040052/FinVision/data/finqa_processed/test_processed.json"
with open(path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 1. 查看数据总数量
print(f"📊 总样本数：{len(data)}")
print("="*50)

# 2. 查看第一条完整数据（检查格式）
sample = data[0]
print("🔍 第一条样本数据：\n")
print(json.dumps(sample, ensure_ascii=False, indent=2))

# 3. 检查必填字段是否齐全
required_fields = ["context", "question", "answer", "reason_program"]
print("\n" + "="*50)
print("✅ 字段检查结果：")
for field in required_fields:
    if field in sample:
        print(f"- {field}：存在 ✓")
    else:
        print(f"- {field}：缺失 ✗")
