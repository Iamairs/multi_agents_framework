import os
import json
import asyncio
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
import time
from pathlib import Path
import uuid
import numpy as np
import pandas as pd

import chromadb
from openai import OpenAI
try:
    import faiss
except ImportError:
    faiss = None
try:
    import weaviate
except ImportError:
    weaviate = None


from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter

from sentence_transformers import SentenceTransformer

from agents.base_agent import BaseAgent, TaskState
from my_utils.log_recording import Logging
from my_utils.llm_client import UniversalLLMClient, ModelConfig, APIType, llm_chat, llm_chat_parallel


class VectorDBType(Enum):
    """向量数据库类型"""
    CHROMA = "chroma"
    FAISS = "faiss"
    WEAVIATE = "weaviate"
    IN_MEMORY = "in_memory"

class EmbeddingType(Enum):
    """嵌入模型类型"""
    OPENAI = "openai"
    SENTENCE_TRANSFORMERS = "sentence_transformers"
    CUSTOM = "custom"

class DocumentType(Enum):
    """文档类型"""
    TEXT = "text"
    PDF = "pdf"
    DOCX = "docx"
    CSV = "csv"
    JSON = "json"
    EXCEL = "excel"
    POWERPOINT = "powerpoint"
    HTML = "html"
    MARKDOWN = "markdown"

@dataclass
class Document:
    """文档数据类"""
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: Optional[str] = None
    source: Optional[str] = None
    doc_type: Optional[DocumentType] = None
    created_at: float = field(default_factory=time.time)

    def __post_init__(self):
        if self.doc_id is None:
            self.doc_id = str(uuid.uuid4())

@dataclass
class DocumentChunk:
    """文档分块数据类"""
    content: str
    chunk_id: str
    doc_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    chunk_index: int = 0
    start_char: int = 0
    end_char: int = 0

    def __post_init__(self):
        if not self.chunk_id:
            # 生成基于内容的唯一ID
            content_hash = hashlib.md5(self.content.encode()).hexdigest()[:8]
            self.chunk_id = f"{self.doc_id}_{self.chunk_index}_{content_hash}"

@dataclass
class SearchResult:
    """搜索结果数据类"""
    chunk: DocumentChunk
    score: float
    rank: int

@dataclass
class RAGConfig:
    """RAG配置"""
    # 向量数据库配置
    vector_db_type: VectorDBType = VectorDBType.CHROMA
    vector_db_path: str = "./rag_data/vector_db"
    collection_name: str = "documents"

    # 嵌入模型配置
    embedding_type: EmbeddingType = EmbeddingType.SENTENCE_TRANSFORMERS
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # 文档处理配置
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_chunks_per_doc: int = 100

    # 检索配置
    top_k: int = 5
    similarity_threshold: float = 0.1
    max_context_length: int = 4000

    # 缓存配置
    enable_cache: bool = True
    cache_ttl: int = 3600  # 1小时

    # 性能配置
    max_concurrent_embeddings: int = 10
    batch_size: int = 32

class BaseEmbeddingModel(ABC):
    """嵌入模型基础类"""

    @abstractmethod
    async def embed_text(self, text: str) -> List[float]:
        """嵌入单个文本"""
        pass

    @abstractmethod
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入文本"""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """嵌入维度"""
        pass

class SentenceTransformersEmbedding(BaseEmbeddingModel, Logging):
    """SentenceTransformers嵌入模型"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        super().__init__()
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.log_info(f"已加载SentenceTransformers模型: {model_name}")

    async def embed_text(self, text: str) -> List[float]:
        """嵌入单个文本"""
        loop = asyncio.get_running_loop()
        embedding = await loop.run_in_executor(
            None, self.model.encode, text
        )
        return embedding.tolist()

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入文本"""
        loop = asyncio.get_running_loop()
        embeddings = await loop.run_in_executor(
            None, self.model.encode, texts
        )
        return embeddings.tolist()

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

class OpenAIEmbedding(BaseEmbeddingModel, Logging):
    """OpenAI嵌入模型"""

    def __init__(self, api_key: str, model: str = "text-embedding-ada-002"):
        super().__init__()

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self._dimension = 1536  # Ada-002的维度
        self.log_info(f"已初始化OpenAI嵌入模型: {model}")

    async def embed_text(self, text: str) -> List[float]:
        """嵌入单个文本"""
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self.client.embeddings.create(
                input=text,
                model=self.model
            )
        )
        return response.data[0].embedding

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入文本"""
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self.client.embeddings.create(
                input=texts,
                model=self.model
            )
        )
        return [item.embedding for item in response.data]

    @property
    def dimension(self) -> int:
        return self._dimension

class BaseVectorStore(ABC):
    """向量存储基础类"""

    @abstractmethod
    async def add_documents(self, chunks: List[DocumentChunk]) -> bool:
        """添加文档块"""
        pass

    @abstractmethod
    async def search(
            self,
            query_embedding: List[float],
            top_k: int = 5,
            filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        """搜索相似文档"""
        pass

    @abstractmethod
    async def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        pass

    @abstractmethod
    async def get_stats(self) -> Dict[str, Any]:
        """获取存储统计信息"""
        pass

class ChromaVectorStore(BaseVectorStore, Logging):
    """ChromaDB向量存储"""

    def __init__(self, config: RAGConfig):
        super().__init__()

        self.config = config
        self.client = chromadb.PersistentClient(path=config.vector_db_path)

        try:
            self.collection = self.client.get_collection(
                name=config.collection_name
            )
            self.log_info(f"已连接到现有集合: {config.collection_name}")
        except Exception:
            self.collection = self.client.create_collection(
                name=config.collection_name,
                metadata={"description": "RAG documents collection"}
            )
            self.log_info(f"已创建新集合: {config.collection_name}")

    async def add_documents(self, chunks: List[DocumentChunk]) -> bool:
        """添加文档块"""
        try:
            ids = [chunk.chunk_id for chunk in chunks]
            documents = [chunk.content for chunk in chunks]
            embeddings = [chunk.embedding for chunk in chunks]
            metadatas = [chunk.metadata for chunk in chunks]

            # 确保嵌入向量不为None
            if any(emb is None for emb in embeddings):
                raise ValueError("所有文档块必须包含嵌入向量")

            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )

            self.log_info(f"已添加 {len(chunks)} 个文档块到ChromaDB")
            return True

        except Exception as e:
            self.log_error(f"添加文档到ChromaDB失败: {e}")
            return False

    async def search(
            self,
            query_embedding: List[float],
            top_k: int = 5,
            filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        """搜索相似文档"""
        try:
            where_clause = filter_metadata if filter_metadata else None

            # query_embeddings为列表，因此可执行多个查询
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause
            )

            search_results = []
            for i, (doc_id, document, metadata, distance) in enumerate(zip(
                    results['ids'][0],
                    results['documents'][0],
                    results['metadatas'][0],
                    results['distances'][0]
            )):
                chunk = DocumentChunk(
                    content=document,
                    chunk_id=doc_id,
                    doc_id=metadata.get('doc_id', ''),
                    metadata=metadata
                )
                # ChromaDB返回距离，转换为相似度分数
                score = 1.0 - distance
                search_results.append((chunk, score))

            return search_results

        except Exception as e:
            self.log_error(f"ChromaDB搜索失败: {e}")
            return []

    async def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        try:
            self.collection.delete(
                where={"doc_id": doc_id}
            )
            self.log_info(f"已删除文档: {doc_id}")
            return True
        except Exception as e:
            self.log_error(f"删除文档失败: {e}")
            return False

    async def get_stats(self) -> Dict[str, Any]:
        """获取存储统计信息"""
        try:
            count = self.collection.count()
            return {
                "total_chunks": count,
                "collection_name": self.config.collection_name,
                "vector_db_type": "ChromaDB"
            }
        except Exception as e:
            self.log_error(f"获取ChromaDB统计信息失败: {e}")
            return {}

class InMemoryVectorStore(BaseVectorStore, Logging):
    """内存向量存储"""

    def __init__(self, config: RAGConfig):
        super().__init__()
        self.config = config
        self.chunks: List[DocumentChunk] = []
        self.embeddings: List[List[float]] = []
        self.log_info("已初始化内存向量存储")

    async def add_documents(self, chunks: List[DocumentChunk]) -> bool:
        """添加文档块"""
        try:
            for chunk in chunks:
                if chunk.embedding is None:
                    raise ValueError("文档块必须包含嵌入向量")
                self.chunks.append(chunk)
                self.embeddings.append(chunk.embedding)

            self.log_info(f"已添加 {len(chunks)} 个文档块到内存存储")
            return True

        except Exception as e:
            self.log_error(f"添加文档到内存存储失败: {e}")
            return False

    async def search(
            self,
            query_embedding: List[float],
            top_k: int = 5,
            filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        """搜索相似文档"""
        if not self.chunks:
            return []

        try:
            # 计算余弦相似度
            query_norm = np.linalg.norm(query_embedding)
            similarities = []

            for i, chunk in enumerate(self.chunks):
                # 应用元数据过滤
                if filter_metadata:
                    if not all(
                            chunk.metadata.get(k) == v
                            for k, v in filter_metadata.items()
                    ):
                        continue

                embedding = np.array(self.embeddings[i])
                embedding_norm = np.linalg.norm(embedding)

                if query_norm == 0 or embedding_norm == 0:
                    similarity = 0.0
                else:
                    similarity = np.dot(query_embedding, embedding) / (query_norm * embedding_norm)

                similarities.append((chunk, float(similarity), i))

            # 按相似度排序并返回top_k
            similarities.sort(key=lambda x: x[1], reverse=True)
            return [(chunk, score) for chunk, score, _ in similarities[:top_k]]

        except Exception as e:
            self.log_error(f"内存存储搜索失败: {e}")
            return []

    async def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        try:
            indices_to_remove = []
            for i, chunk in enumerate(self.chunks):
                if chunk.doc_id == doc_id:
                    indices_to_remove.append(i)

            # 从后往前删除以避免索引问题
            for i in reversed(indices_to_remove):
                del self.chunks[i]
                del self.embeddings[i]

            self.log_info(f"已删除文档: {doc_id}, 移除了 {len(indices_to_remove)} 个块")
            return True

        except Exception as e:
            self.log_error(f"删除文档失败: {e}")
            return False

    async def get_stats(self) -> Dict[str, Any]:
        """获取存储统计信息"""
        return {
            "total_chunks": len(self.chunks),
            "vector_db_type": "InMemory"
        }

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

class RAGSystem(Logging):
    """RAG系统主类"""

    def __init__(self, config: RAGConfig):
        super().__init__()
        self.config = config

        # 初始化组件
        self.embedding_model = self._create_embedding_model()
        self.vector_store = self._create_vector_store()
        self.document_processor = DocumentProcessor(config)

        # 关键词索引
        self.keyword_index = {}
        self._build_keyword_index()

        # 缓存
        self._search_cache: Dict[str, Tuple[List[SearchResult], float]] = {}

        # 统计信息
        self._stats = {
            "documents_processed": 0,
            "chunks_created": 0,
            "searches_performed": 0,
            "cache_hits": 0,
            "total_processing_time": 0.0
        }


        self.log_info("RAG系统初始化完成")

    def _create_embedding_model(self) -> BaseEmbeddingModel:
        """创建嵌入模型"""
        if self.config.embedding_type == EmbeddingType.OPENAI:
            # 需要从配置或环境变量获取API密钥
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("需要设置OPENAI_API_KEY环境变量")
            return OpenAIEmbedding(api_key, self.config.embedding_model)

        elif self.config.embedding_type == EmbeddingType.SENTENCE_TRANSFORMERS:
            return SentenceTransformersEmbedding(self.config.embedding_model)

        else:
            raise ValueError(f"不支持的嵌入类型: {self.config.embedding_type}")

    def _create_vector_store(self) -> BaseVectorStore:
        """创建向量存储"""
        if self.config.vector_db_type == VectorDBType.CHROMA:
            return ChromaVectorStore(self.config)
        elif self.config.vector_db_type == VectorDBType.IN_MEMORY:
            return InMemoryVectorStore(self.config)
        else:
            raise ValueError(f"不支持的向量数据库类型: {self.config.vector_db_type}")

    async def add_document_from_file(
            self,
            file_path: str,
            metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """从文件添加文档"""
        start_time = time.time()

        try:
            # 处理文档
            document = await self.document_processor.process_file(file_path, metadata)

            # 分割文档
            chunks = await self.document_processor.split_document(document)

            # 生成嵌入
            await self._generate_embeddings(chunks)

            # 存储到向量数据库
            success = await self.vector_store.add_documents(chunks)

            if success:
                self._stats["documents_processed"] += 1
                self._stats["chunks_created"] += len(chunks)
                self.log_info(f"已成功添加文档: {file_path}, 生成 {len(chunks)} 个块")
            else:
                raise Exception("向量存储失败")

            return document.doc_id

        except Exception as e:
            self.log_error(f"添加文档失败: {e}")
            raise
        finally:
            self._stats["total_processing_time"] += time.time() - start_time

    async def add_document_from_text(
            self,
            text: str,
            metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """从文本添加文档"""
        start_time = time.time()

        try:
            # 创建文档对象
            document = Document(
                content=text,
                metadata=metadata or {},
                doc_type=DocumentType.TEXT
            )

            # 分割文档
            chunks = await self.document_processor.split_document(document)

            # 生成嵌入
            await self._generate_embeddings(chunks)

            # 存储到向量数据库
            success = await self.vector_store.add_documents(chunks)

            if success:
                self._stats["documents_processed"] += 1
                self._stats["chunks_created"] += len(chunks)
                self.log_info(f"已成功添加文本文档, 生成 {len(chunks)} 个块")
            else:
                raise Exception("向量存储失败")

            return document.doc_id

        except Exception as e:
            self.log_error(f"添加文本文档失败: {e}")
            raise
        finally:
            self._stats["total_processing_time"] += time.time() - start_time

    async def vector_search(
            self,
            query: str,
            top_k: Optional[int] = None,
            filter_metadata: Optional[Dict[str, Any]] = None,
            use_cache: bool = True
    ) -> List[SearchResult]:
        """搜索相关文档"""
        top_k = top_k or self.config.top_k

        # 检查缓存
        cache_key = self._get_cache_key(query, top_k, filter_metadata)
        if use_cache and self.config.enable_cache and cache_key in self._search_cache:
            cached_results, cache_time = self._search_cache[cache_key]
            if time.time() - cache_time < self.config.cache_ttl:
                self._stats["cache_hits"] += 1
                self.log_debug("使用缓存的搜索结果")
                return cached_results

        try:
            # 生成查询嵌入
            query_embedding = await self.embedding_model.embed_text(query)

            # 搜索向量数据库
            raw_results = await self.vector_store.search(
                query_embedding, top_k, filter_metadata
            )

            # 过滤低相似度结果
            filtered_results = [
                (chunk, score) for chunk, score in raw_results
                if score >= self.config.similarity_threshold
            ]

            # 创建搜索结果对象
            search_results = [
                SearchResult(chunk=chunk, score=score, rank=i + 1)
                for i, (chunk, score) in enumerate(filtered_results)
            ]

            # 缓存结果
            if use_cache and self.config.enable_cache:
                self._search_cache[cache_key] = (search_results, time.time())

            self._stats["searches_performed"] += 1
            self.log_info(f"搜索完成: 查询='{query}', 返回 {len(search_results)} 个结果")

            return search_results

        except Exception as e:
            self.log_error(f"搜索失败: {e}")
            return []

    async def keyword_search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """关键词检索"""
        import jieba
        from collections import Counter

        # 分词
        query_words = list(jieba.cut(query))

        # 计算TF-IDF分数（简化版）
        scores = {}
        for chunk_id, doc_words in self.keyword_index.items():
            score = 0
            for word in query_words:
                if word in doc_words:
                    # 简单的TF-IDF计算
                    tf = doc_words[word] / sum(doc_words.values())
                    idf = len(self.keyword_index) / sum(1 for doc in self.keyword_index.values() if word in doc)
                    score += tf * idf
            scores[chunk_id] = score

        # 排序并返回结果
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # 转换为SearchResult格式
        results = []
        for rank, (chunk_id, score) in enumerate(sorted_results[:top_k]):
            # 这里需要从向量库获取对应的chunk
            chunk = await self._get_chunk_by_id(chunk_id)
            if chunk:
                results.append(SearchResult(chunk=chunk, score=score, rank=rank + 1))

        return results

    def _build_keyword_index(self):
        """构建关键词索引"""
        # 从向量数据库获取所有文档块并建立索引

        pass

    async def get_context_for_query(
            self,
            query: str,
            max_length: Optional[int] = None
    ) -> str:
        """为查询获取相关上下文"""
        max_length = max_length or self.config.max_context_length

        search_results = await self.vector_search(query)

        if not search_results:
            return ""

        # 构建上下文，确保不超过最大长度
        context_parts = []
        current_length = 0

        for result in search_results:
            chunk_text = result.chunk.content

            # 添加元数据信息
            source = result.chunk.metadata.get('source', 'Unknown')
            chunk_info = f"[来源: {source}, 相似度: {result.score:.3f}]\n{chunk_text}\n"

            if current_length + len(chunk_info) > max_length:
                # 如果添加这个块会超过限制，就截断
                remaining_length = max_length - current_length
                if remaining_length > 100:  # 至少保留100个字符
                    truncated_chunk = chunk_info[:remaining_length - 3] + "..."
                    context_parts.append(truncated_chunk)
                break

            context_parts.append(chunk_info)
            current_length += len(chunk_info)

        return "\n---\n".join(context_parts)

    async def _generate_embeddings(self, chunks: List[DocumentChunk]) -> None:
        """为文档块生成嵌入"""
        texts = [chunk.content for chunk in chunks]

        # 批量生成嵌入
        embeddings = await self.embedding_model.embed_batch(texts)

        # 分配嵌入到对应的块
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        self.log_debug(f"已生成 {len(chunks)} 个文档块的嵌入")

    def _get_cache_key(
            self,
            query: str,
            top_k: int,
            filter_metadata: Optional[Dict[str, Any]]
    ) -> str:
        """生成缓存键"""
        cache_data = {
            "query": query,
            "top_k": top_k,
            "filter": filter_metadata
        }
        cache_str = json.dumps(cache_data, sort_keys=True)
        return hashlib.md5(cache_str.encode()).hexdigest()

    async def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        success = await self.vector_store.delete_document(doc_id)
        if success:
            # 清除相关缓存
            self._clear_cache()
            self.log_info(f"已删除文档: {doc_id}")
        return success

    async def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        vector_stats = await self.vector_store.get_stats()

        return {
            **self._stats,
            **vector_stats,
            "cache_size": len(self._search_cache),
            "embedding_model": self.config.embedding_model,
            "vector_db_type": self.config.vector_db_type.value
        }

    def _clear_cache(self) -> None:
        """清除搜索缓存"""
        self._search_cache.clear()
        self.log_debug("已清除搜索缓存")

    async def batch_add_documents(
            self,
            file_paths: List[str],
            metadata_list: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """批量添加文档"""
        if metadata_list and len(metadata_list) != len(file_paths):
            raise ValueError("元数据列表长度必须与文件路径列表长度相同")

        doc_ids = []
        semaphore = asyncio.Semaphore(self.config.max_concurrent_embeddings)

        async def process_single_file(i: int, file_path: str) -> str:
            async with semaphore:
                metadata = metadata_list[i] if metadata_list else None
                return await self.add_document_from_file(file_path, metadata)

        tasks = [
            process_single_file(i, file_path)
            for i, file_path in enumerate(file_paths)
        ]

        try:
            doc_ids = await asyncio.gather(*tasks)
            self.log_info(f"批量添加完成: {len(doc_ids)} 个文档")
            return doc_ids
        except Exception as e:
            self.log_error(f"批量添加文档失败: {e}")
            raise

class RAGAgent(BaseAgent):
    """集成RAG功能的Agent"""

    def __init__(
            self,
            rag_config: RAGConfig,
            max_epochs: int = 50,
            max_concurrency: int = 10
    ):
        super().__init__(max_epochs, max_concurrency)
        self.rag_system = RAGSystem(rag_config)
        self.rag_config = rag_config

    async def add_knowledge_base(
            self,
            file_paths: List[str],
            metadata_list: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """添加知识库文档"""
        return await self.rag_system.batch_add_documents(file_paths, metadata_list)

    async def _enhance_messages_with_rag(
            self,
            messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """使用RAG增强消息"""
        if not messages:
            return messages

        # 获取最后一个用户消息
        last_user_message = None
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user_message = msg.get("content", "")
                break

        if not last_user_message:
            return messages

        # 搜索相关上下文
        context = await self.rag_system.get_context_for_query(last_user_message)

        if not context:
            return messages

        # 创建增强的消息
        enhanced_messages = messages.copy()

        # 在最后一个用户消息前插入上下文
        context_message = {
            "role": "system",
            "content": f"以下是相关的上下文信息，请参考这些信息回答用户问题：\n\n{context}"
        }

        # 找到最后一个用户消息的位置并插入上下文
        for i in range(len(enhanced_messages) - 1, -1, -1):
            if enhanced_messages[i].get("role") == "user":
                enhanced_messages.insert(i, context_message)
                break

        self.log_info("已使用RAG增强消息上下文")
        return enhanced_messages

    async def _process_single_task(
            self,
            task,
            model_name: str,
            temperature: float,
            tool_choice: str,
            use_rag: bool = True,
            **kwargs
    ) -> None:
        """处理单个任务（集成RAG）"""

        self.log_info(f"任务 {task.task_id} 开始第 {task.current_epoch + 1} 轮处理（RAG增强）")

        try:
            task.state = TaskState.PROCESSING

            messages = task.get_messages_dict()

            # 使用RAG增强消息
            if use_rag:
                messages = await self._enhance_messages_with_rag(messages)

            payload = {
                "messages": messages,
                "model_name": model_name,
                "temperature": temperature,
                **kwargs
            }

            if self.tool_manager.tools:
                payload["tools"] = self.tool_manager.tools
                payload["tool_choice"] = tool_choice

            response = llm_chat(**payload)

            await self._handle_response(task, response)
            self._stats["successful_requests"] += 1

        except Exception as e:
            self.log_error(f"处理任务 {task.task_id} 时发生错误: {e}")
            task.state = TaskState.ERROR
            self._stats["failed_requests"] += 1

        finally:
            task.current_epoch += 1
            self._stats["total_requests"] += 1

    async def _process_multiple_tasks(
            self,
            tasks,
            model_name: str,
            temperature: float,
            tool_choice: str,
            max_wait_times: int,
            use_rag: bool = True,
            **kwargs
    ) -> None:
        """并行处理多个任务（集成RAG）"""

        self.log_info(f"开始并行处理 {len(tasks)} 个任务（RAG增强）")

        try:
            # 更新任务状态
            for task in tasks:
                task.state = TaskState.PROCESSING

            # 为每个任务获取并增强消息
            enhanced_messages_list = []
            for task in tasks:
                messages = task.get_messages_dict()
                if use_rag:
                    messages = await self._enhance_messages_with_rag(messages)
                enhanced_messages_list.append(messages)

            payload = {
                "messages_list": enhanced_messages_list,
                "model_name": model_name,
                "temperature": temperature,
                "max_concurrency": self.max_concurrency,
                **kwargs
            }

            if self.tool_manager.tools:
                payload["tools"] = self.tool_manager.tools
                payload["tool_choice"] = tool_choice

            responses = await llm_chat_parallel(**payload)

            # 处理响应
            for task, response in zip(tasks, responses):
                try:
                    await self._handle_response(task, response)
                    self._stats["successful_requests"] += 1
                except Exception as e:
                    self.log_error(f"处理任务 {task.task_id} 的响应时发生错误: {e}")
                    task.state = TaskState.ERROR
                    self._stats["failed_requests"] += 1
                finally:
                    task.current_epoch += 1

        except Exception as e:
            self.log_error(f"并行处理任务时发生错误: {e}")
            for task in tasks:
                task.state = TaskState.ERROR
                task.current_epoch += 1
                self._stats["failed_requests"] += 1

        finally:
            self._stats["total_requests"] += len(tasks)

    async def get_rag_stats(self) -> Dict[str, Any]:
        """获取RAG系统统计信息"""
        return await self.rag_system.get_stats()


# 工厂函数
def create_rag_config(
        vector_db_type: str = "chroma",
        embedding_type: str = "sentence_transformers",
        embedding_model: str = "all-MiniLM-L6-v2",
        **kwargs
) -> RAGConfig:
    """创建RAG配置"""
    return RAGConfig(
        vector_db_type=VectorDBType(vector_db_type),
        embedding_type=EmbeddingType(embedding_type),
        embedding_model=embedding_model,
        **kwargs
    )


# 使用示例
async def example_rag_usage():
    """RAG系统使用示例"""

    # 创建RAG配置
    rag_config = create_rag_config(
        vector_db_type="in_memory",  # 使用内存存储便于测试
        embedding_type="sentence_transformers",
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=500,
        top_k=3
    )

    # 创建RAG系统
    rag_system = RAGSystem(rag_config)

    # 添加文档
    try:
        # 从文本添加
        doc_id1 = await rag_system.add_document_from_text(
            "人工智能是计算机科学的一个分支，致力于创造能够执行通常需要人类智能的任务的机器。",
            metadata={"topic": "AI", "language": "zh", "source": "example_text"}
        )

        # 从文件添加（如果文件存在）
        doc_id2 = await rag_system.add_document_from_file(
            "E:/个人文档/pdf/2024年信息与通信工程学院研究生学业奖学金评定实施细则.pdf",
            metadata={"topic": "ML", "language": "zh"}
        )

        # 搜索相关文档
        results = await rag_system.search("哪些情况会被取消当年评奖资格", top_k=3, filter_metadata={"topic": "ML"})

        print("搜索结果:")
        for result in results:
            print(f"相似度: {result.score:.3f}")
            print(f"内容: {result.chunk.content}")
            print("---")

        print("\n\n---------------------------------\n\n")

        # 获取上下文
        context = await rag_system.get_context_for_query("哪些情况会被取消当年评奖资格")
        print(f"上下文: {context}")

        # 获取统计信息
        stats = await rag_system.get_stats()
        print(f"统计信息: {stats}")

    except Exception as e:
        print(f"RAG示例运行出错: {e}")


async def example_rag_agent_usage():
    """RAG Agent使用示例"""

    # 创建RAG配置
    rag_config = create_rag_config(
        vector_db_type="in_memory",
        embedding_type="sentence_transformers"
    )

    # 创建RAG Agent
    rag_agent = RAGAgent(rag_config, max_epochs=5)

    # 添加知识库
    await rag_agent.add_knowledge_base([
        "E:/个人文档/pdf/2024年信息与通信工程学院研究生学业奖学金评定实施细则.pdf",
        # "path/to/doc2.txt"
    ])

    # 运行对话（会自动使用RAG增强）
    results = await rag_agent.run_loop(
        model_name="gpt-4.1-mini-yunwu",
        user_inputs=["论文加分是如何计算的？", "哪些情况会被取消当年评奖资格？"],
        system_prompt="你是一个AI助手，请基于提供的上下文信息回答问题。"
    )

    print("对话结果:", results)
    print("RAG统计:", await rag_agent.get_rag_stats())


if __name__ == "__main__":
    # 运行示例
    # asyncio.run(example_rag_usage())
    asyncio.run(example_rag_agent_usage())