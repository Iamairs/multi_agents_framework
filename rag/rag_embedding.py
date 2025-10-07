
from abc import ABC, abstractmethod
from typing import List
import asyncio
from openai import OpenAI

from sentence_transformers import SentenceTransformer

from my_utils.log_recording import Logging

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
