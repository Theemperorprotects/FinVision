from dataclasses import dataclass
from typing import List, Optional
import fitz
import pdfplumber
from pathlib import Path

@dataclass
class DocumentChunk:
    """项目统一的文档分块数据结构"""
    chunk_id: str
    source: str
    page_num: int
    chunk_type: str
    content: str
    metadata: dict = None

class FinancialDocumentProcessor:
    """金融财报PDF多模态解析器：提取文本 + 表格 + 语义分块"""
    def __init__(self):
        pass

    def process_pdf(self, pdf_path: str) -> List[DocumentChunk]:
        """主入口：处理单个PDF，返回所有分块"""
        chunks = []
        doc_name = Path(pdf_path).stem

        # 提取表格
        table_chunks = self._extract_tables(pdf_path, doc_name)
        chunks.extend(table_chunks)

        # 提取文本并分块
        text_chunks = self._extract_text_chunks(pdf_path, doc_name)
        chunks.extend(text_chunks)

        print(f"处理完成：{doc_name} | 文本块：{len(text_chunks)} | 表格块：{len(table_chunks)}")
        return chunks
   
    def _extract_tables(self, pdf_path: str, doc_name: str) -> List[DocumentChunk]:
        """提取PDF表格，转为Markdown格式"""
        chunks = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_idx, page in enumerate(pdf.pages):
                    tables = page.extract_tables()
                    for table_idx, table in enumerate(tables):
                        if not table or len(table) < 2:
                            continue
                        md_content = self._table_to_markdown(table)
                        chunks.append(DocumentChunk(
                            chunk_id=f"{doc_name}_table_{page_idx}_{table_idx}",
                            source=doc_name,
                            page_num=page_idx,
                            chunk_type="table",
                            content=md_content
                        ))
        except Exception as e:
            print(f"表格提取失败：{e}")
        return chunks
    
    def _extract_text_chunks(self, pdf_path: str, doc_name: str) -> List[DocumentChunk]:
        """提取文本并做语义分块"""
        chunks = []
        try:
            doc = fitz.open(pdf_path)
            for page_idx in range(len(doc)):
                text = doc[page_idx].get_text("text")
                if not text.strip():
                    continue
                split_chunks = self._semantic_split(text)
                for chunk_idx, chunk in enumerate(split_chunks):
                    chunks.append(DocumentChunk(
                        chunk_id=f"{doc_name}_text_{page_idx}_{chunk_idx}",
                        source=doc_name,
                        page_num=page_idx,
                        chunk_type="text",
                        content=chunk
                    ))
            doc.close()
        except Exception as e:
            print(f"⚠️ 文本提取失败：{e}")
        return chunks

    def _semantic_split(self, text: str, max_chunk_size: int = 400) -> List[str]:
        """按段落智能分块，保证语义完整"""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []
        current_chunk = ""
        for para in paragraphs:
            if len(current_chunk) + len(para) <= max_chunk_size:
                current_chunk += para + "\n\n"
            else:
                chunks.append(current_chunk.strip())
                current_chunk = para + "\n\n"
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        return chunks

    def _table_to_markdown(self, table: list) -> str:
        """表格转Markdown，方便大模型理解"""
        if not table:
            return ""
        md = []
        header = [str(col or "") for col in table[0]]
        md.append("| " + " | ".join(header) + " |")
        md.append("|" + "---|" * len(header))
        for row in table[1:]:
            row_str = [str(cell or "") for cell in row]
            md.append("| " + " | ".join(row_str) + " |")
        return "\n".join(md)