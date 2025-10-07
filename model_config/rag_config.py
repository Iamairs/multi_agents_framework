"""RAG系统配置模块"""

import os
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import yaml
import json

from rag.rag_system import RAGConfig, VectorDBType, EmbeddingType


@dataclass
class RAGEnvironmentConfig:
    """RAG环境配置"""
    # 数据目录
    data_dir: str = "./rag_data"
    vector_db_dir: str = "./rag_data/vector_db"
    cache_dir: str = "./rag_data/cache"
    logs_dir: str = "./rag_data/logs"

    # API配置
    openai_api_key: Optional[str] = None
    huggingface_token: Optional[str] = None

    # 性能配置
    max_workers: int = 4
    memory_limit_gb: float = 8.0
    gpu_enabled: bool = False

    def __post_init__(self):
        """从环境变量加载配置"""
        self.openai_api_key = self.openai_api_key or os.getenv("OPENAI_API_KEY")
        self.huggingface_token = self.huggingface_token or os.getenv("HUGGINGFACE_TOKEN")


class RAGConfigManager:
    """RAG配置管理器"""

    DEFAULT_CONFIGS = {
        "development": RAGConfig(
            vector_db_type=VectorDBType.IN_MEMORY,
            embedding_type=EmbeddingType.SENTENCE_TRANSFORMERS,
            embedding_model="all-MiniLM-L6-v2",
            chunk_size=500,
            chunk_overlap=50,
            top_k=3,
            similarity_threshold=0.5,
            enable_cache=True,
            max_concurrent_embeddings=2
        ),

        "production": RAGConfig(
            vector_db_type=VectorDBType.CHROMA,
            embedding_type=EmbeddingType.SENTENCE_TRANSFORMERS,
            embedding_model="all-mpnet-base-v2",
            chunk_size=1000,
            chunk_overlap=200,
            top_k=5,
            similarity_threshold=0.7,
            enable_cache=True,
            max_concurrent_embeddings=10,
            batch_size=64
        ),

        "openai": RAGConfig(
            vector_db_type=VectorDBType.CHROMA,
            embedding_type=EmbeddingType.OPENAI,
            embedding_model="text-embedding-ada-002",
            embedding_dimension=1536,
            chunk_size=1000,
            chunk_overlap=200,
            top_k=5,
            similarity_threshold=0.8,
            enable_cache=True,
            max_concurrent_embeddings=5
        )
    }

    @classmethod
    def get_config(cls, config_name: str = "development") -> RAGConfig:
        """获取预定义配置"""
        if config_name not in cls.DEFAULT_CONFIGS:
            raise ValueError(f"未知配置: {config_name}")
        return cls.DEFAULT_CONFIGS[config_name]

    @classmethod
    def load_from_file(cls, config_path: str) -> RAGConfig:
        """从文件加载配置"""
        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

        if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
        else:
            raise ValueError("配置文件必须是YAML或JSON格式")

        return cls._dict_to_config(config_dict)

    @classmethod
    def save_to_file(cls, config: RAGConfig, config_path: str) -> None:
        """保存配置到文件"""
        config_path = Path(config_path)
        config_dict = asdict(config)

        # 转换枚举为字符串
        config_dict['vector_db_type'] = config.vector_db_type.value
        config_dict['embedding_type'] = config.embedding_type.value

        if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        elif config_path.suffix.lower() == '.json':
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError("配置文件必须是YAML或JSON格式")

    @classmethod
    def _dict_to_config(cls, config_dict: Dict[str, Any]) -> RAGConfig:
        """将字典转换为RAGConfig"""
        # 转换枚举字段
        if 'vector_db_type' in config_dict:
            config_dict['vector_db_type'] = VectorDBType(config_dict['vector_db_type'])
        if 'embedding_type' in config_dict:
            config_dict['embedding_type'] = EmbeddingType(config_dict['embedding_type'])

        return RAGConfig(**config_dict)


def create_directories(env_config: RAGEnvironmentConfig) -> None:
    """创建必要的目录"""
    from pathlib import Path

    directories = [
        env_config.data_dir,
        env_config.vector_db_dir,
        env_config.cache_dir,
        env_config.logs_dir
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


# 配置文件模板
RAG_CONFIG_TEMPLATE = """
# RAG系统配置文件

# 向量数据库配置
vector_db_type: "chroma"  # chroma, faiss, weaviate, in_memory
vector_db_path: "./rag_data/vector_db"
collection_name: "documents"

# 嵌入模型配置
embedding_type: "sentence_transformers"  # openai, sentence_transformers, custom
embedding_model: "all-mpnet-base-v2"
embedding_dimension: 768

# 文档处理配置
chunk_size: 1000
chunk_overlap: 200
max_chunks_per_doc: 100

# 检索配置
top_k: 5
similarity_threshold: 0.7
max_context_length: 4000

# 缓存配置
enable_cache: true
cache_ttl: 3600

# 性能配置
max_concurrent_embeddings: 10
batch_size: 32
"""