import sys
import torch

# ===================== 1. 检查Python版本 =====================
print("="*50)
print(f"🐍 Python版本: {sys.version}")
py_version = sys.version_info
if py_version.major == 3 and py_version.minor == 10:
    print("✅ Python版本合格 (3.10.x)")
else:
    print("❌ Python版本不匹配，需要3.10")

# ===================== 2. 检查PyTorch + CUDA =====================
print("\n" + "="*50)
print(f"🔥 PyTorch版本: {torch.__version__}")
print(f"🖥️  CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"🎯  CUDA版本: {torch.version.cuda}")
    print(f"💾  GPU型号: {torch.cuda.get_device_name(0)}")
    print("✅ GPU环境合格，支持模型推理")
else:
    print("❌ CUDA不可用，无法运行大模型")

# ===================== 3. 检查项目所有核心依赖 =====================
print("\n" + "="*50)
print("📦 项目依赖库检查")
required_packages = [
    # 核心框架
    "torch", "transformers", "accelerate",
    # 智能体
    "langchain", "langchain_community", "langgraph",
    # 文档处理
    "pymupdf", "pdfplumber",
    # 检索
    "faiss", "sentence_transformers", "rank_bm25", "jieba",
    # 模型下载
    "modelscope",
    # 前端/部署
    "gradio", "fastapi", "uvicorn",
    # 工具
    "loguru", "pandas", "numpy", "tqdm"
]

import importlib
all_ok = True
for pkg in required_packages:
    try:
        importlib.import_module(pkg.replace("-", "_"))
        print(f"✅ {pkg}")
    except ImportError:
        print(f"❌ {pkg} 缺失")
        all_ok = False

print("\n" + "="*50)
if all_ok and torch.cuda.is_available() and py_version.minor == 10:
    print("🎉 【环境全部合格】可以开始编写项目代码！")
else:
    print("⚠️  环境存在缺失，我会帮你修复！")
