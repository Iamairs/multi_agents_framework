import asyncio
import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import pandas as pd

from langchain_text_splitters import RecursiveCharacterTextSplitter

from my_utils.log_recording import Logging
from rag.rag_types import RAGConfig, Document, DocumentChunk, DocumentType


class DocumentProcessor(Logging):
    """文档处理器"""

    def __init__(self, config: RAGConfig):
        super().__init__()
        self.config = config

        # 初始化文本分割器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len
        )

    async def process_file(self, file_path: str, metadata: Optional[Dict[str, Any]] = None) -> Document:
        """处理文件"""
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        # 确定文档类型
        doc_type = self._detect_document_type(file_path)

        # 加载文档内容
        content = await self._load_document_content(file_path, doc_type)

        # 创建文档对象
        doc_metadata = metadata or {}
        doc_metadata.update({
            "source": str(file_path),
            "file_size": file_path.stat().st_size,
            "file_modified": file_path.stat().st_mtime,
            "doc_type": doc_type.value
        })

        document = Document(
            content=content,
            metadata=doc_metadata,
            source=str(file_path),
            doc_type=doc_type
        )

        self.log_info(f"已处理文档: {file_path}, 内容长度: {len(content)}")
        return document

    async def split_document(self, document: Document) -> List[DocumentChunk]:
        """分割文档"""
        try:
            # 分割文本
            loop = asyncio.get_running_loop()
            text_chunks = await loop.run_in_executor(
                None, self.text_splitter.split_text, document.content
            )

            # 限制块数量
            if len(text_chunks) > self.config.max_chunks_per_doc:
                text_chunks = text_chunks[:self.config.max_chunks_per_doc]
                self.log_warning(
                    f"文档块数量超过限制，已截断为 {self.config.max_chunks_per_doc} 块"
                )

            # 创建文档块对象
            chunks = []
            start_char = 0

            for i, chunk_text in enumerate(text_chunks):
                chunk_metadata = document.metadata.copy()
                chunk_metadata.update({
                    "chunk_index": i,
                    "total_chunks": len(text_chunks),
                    "doc_id": document.doc_id
                })

                end_char = start_char + len(chunk_text)

                chunk = DocumentChunk(
                    content=chunk_text,
                    chunk_id="",  # 将在__post_init__中生成
                    doc_id=document.doc_id,
                    metadata=chunk_metadata,
                    chunk_index=i,
                    start_char=start_char,
                    end_char=end_char
                )

                chunks.append(chunk)
                start_char = end_char

            self.log_info(f"文档已分割为 {len(chunks)} 个块")
            return chunks

        except Exception as e:
            self.log_error(f"分割文档失败: {e}")
            raise

    def _detect_document_type(self, file_path: Path) -> DocumentType:
        """检测文档类型"""
        suffix = file_path.suffix.lower()

        type_mapping = {
            '.txt': DocumentType.TEXT,
            '.pdf': DocumentType.PDF,
            '.docx': DocumentType.DOCX,
            '.doc': DocumentType.DOCX,
            '.csv': DocumentType.CSV,
            '.json': DocumentType.JSON,
            '.html': DocumentType.HTML,
            '.htm': DocumentType.HTML,
            '.md': DocumentType.MARKDOWN,
            '.markdown': DocumentType.MARKDOWN
        }

        return type_mapping.get(suffix, DocumentType.TEXT)

    async def _load_document_content(self, file_path: Path, doc_type: DocumentType) -> str:
        """加载文档内容"""
        loop = asyncio.get_running_loop()

        try:
            if doc_type == DocumentType.TEXT:
                # 直接读取文本文件
                return await loop.run_in_executor(
                    None, lambda: file_path.read_text(encoding='utf-8')
                )
            elif doc_type == DocumentType.PDF:
                # 读取PDF文件
                from pypdf import PdfReader
                def read_pdf():
                    reader = PdfReader(str(file_path))
                    return "\n".join(page.extract_text() for page in reader.pages)

                return await loop.run_in_executor(None, read_pdf)

            elif doc_type == DocumentType.DOCX:
                # 读取DOCX文件
                from docx import Document as DocxDocument
                def read_docx():
                    doc = DocxDocument(str(file_path))
                    return "\n".join(paragraph.text for paragraph in doc.paragraphs)

                return await loop.run_in_executor(None, read_docx)

            elif doc_type == DocumentType.CSV:
                # 读取CSV文件
                def read_csv():
                    df = pd.read_csv(str(file_path))
                    return df.to_string()

                return await loop.run_in_executor(None, read_csv)

            elif doc_type == DocumentType.JSON:
                # 读取JSON文件
                def read_json():
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    return json.dumps(data, ensure_ascii=False, indent=2)

                return await loop.run_in_executor(None, read_json)
            elif doc_type == DocumentType.EXCEL:
                # 读取Excel文件
                def read_excel():
                    # 读取所有工作表
                    excel_file = pd.ExcelFile(str(file_path))
                    content_parts = []

                    for sheet_name in excel_file.sheet_names:
                        df = pd.read_excel(excel_file, sheet_name=sheet_name)
                        content_parts.append(f"工作表: {sheet_name}")
                        content_parts.append(df.to_string())
                        content_parts.append("\n" + "=" * 50 + "\n")

                    return "\n".join(content_parts)

                return await loop.run_in_executor(None, read_excel)

            elif doc_type == DocumentType.POWERPOINT:
                # 读取PowerPoint文件
                from pptx import Presentation
                loop = asyncio.get_running_loop()

                def read_pptx():
                    prs = Presentation(str(file_path))
                    content_parts = []

                    for i, slide in enumerate(prs.slides):
                        content_parts.append(f"幻灯片 {i + 1}:")
                        for shape in slide.shapes:
                            if hasattr(shape, "text"):
                                content_parts.append(shape.text)
                        content_parts.append("\n" + "-" * 30 + "\n")

                    return "\n".join(content_parts)

                return await loop.run_in_executor(None, read_pptx)
            else:
                # 默认按文本处理
                return await loop.run_in_executor(
                    None, lambda: file_path.read_text(encoding='utf-8')
                )

        except Exception as e:
            self.log_error(f"加载文档内容失败: {e}")
            raise
