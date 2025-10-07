from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

import chromadb

from my_utils.log_recording import Logging
from rag.rag_types import DocumentChunk, RAGConfig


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
