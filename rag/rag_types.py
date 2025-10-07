import hashlib
import uuid
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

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
    search_type: str
    explanation: Optional[Dict[str, Any]] = None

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
