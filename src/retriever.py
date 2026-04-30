# 基础工具
import numpy as np
import jieba
import torch
from typing import List, Dict, Tuple

# 🔥 你要的【官方原生代码】
from transformers import AutoTokenizer, AutoModel

# 向量检索
import faiss

# BM25 检索
from rank_bm25 import BM25Okapi

from src.document_processor import DocumentChunk

class HybridRetriever:
    """
    官方Transformers库调用 线上向量模型
    模型：sentence-transformers/all-MiniLM-L6-v2
    真实向量编码 + 混合检索
    """
    def __init__(
        self,
        # 🔥 官方模型ID（直接线上调用，不是本地路径！）
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        topk: int = 5
    ):
        self.topk = topk
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # ==============================
        # 你提供的 官方原版代码！
        # 直接线上调用，无本地文件
        # ==============================
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)

        # 索引
        self.chunks: List[DocumentChunk] = []
        self.bm25: BM25Okapi = None
        self.faiss_index = None
        self.corpus_tokens: List[List[str]] = []

    # 官方标准向量编码
    def encode_text(self, texts: List[str]) -> np.ndarray:
        encoded_input = self.tokenizer(
            texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            model_output = self.model(**encoded_input)

        # 官方 mean pooling
        token_embeddings = model_output[0]
        attention_mask = encoded_input["attention_mask"]
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sentence_embeddings = torch.sum(token_embeddings * mask, dim=1) / torch.clamp(mask.sum(1), min=1e-9)
        sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        return sentence_embeddings.cpu().numpy()

    def build_index(self, chunks: List[DocumentChunk]):
        self.chunks = chunks
        corpus = [chunk.content for chunk in chunks]

        # BM25 索引
        self.corpus_tokens = [list(jieba.cut(text)) for text in corpus]
        self.bm25 = BM25Okapi(self.corpus_tokens)

        # 官方向量索引
        embeddings = self.encode_text(corpus)
        dimension = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatL2(dimension)
        self.faiss_index.add(embeddings)

        print(f"✅ 索引构建完成：共 {len(chunks)} 个文档块")

    def bm25_search(self, query: str) -> List[Tuple[DocumentChunk, float]]:
        query_tokens = list(jieba.cut(query))
        scores = self.bm25.get_scores(query_tokens)
        results = [(self.chunks[i], s) for i, s in enumerate(scores)]
        return sorted(results, key=lambda x: x[1], reverse=True)

    def vector_search(self, query: str) -> List[Tuple[DocumentChunk, float]]:
        query_emb = self.encode_text([query])
        distances, indices = self.faiss_index.search(query_emb, k=self.topk * 2)
        return [(self.chunks[idx], 1 - dist) for idx, dist in zip(indices[0], distances[0])]

    def hybrid_search(self, query: str) -> List[DocumentChunk]:
        bm25_res = self.bm25_search(query)
        vec_res = self.vector_search(query)

        score_map = {}
        chunk_map = {}
        for chunk, s in bm25_res[:self.topk*2]:
            score_map[chunk.chunk_id] = s * 0.6
            chunk_map[chunk.chunk_id] = chunk
        for chunk, s in vec_res[:self.topk*2]:
            score_map[chunk.chunk_id] = score_map.get(chunk.chunk_id, 0) + s * 0.4
            chunk_map[chunk.chunk_id] = chunk

        sorted_ids = sorted(score_map.keys(), key=lambda x: score_map[x], reverse=True)
        return [chunk_map[i] for i in sorted_ids[:self.topk]]