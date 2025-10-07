"""
RAG搜索模块 - 支持向量搜索、关键词搜索和混合搜索
"""

import asyncio
import math
import time
import json
import hashlib
from typing import Dict, List, Optional, Any, Tuple, Union
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum
import re

# 中文分词
try:
    import jieba
    import jieba.analyse
except ImportError:
    jieba = None
    print("Warning: jieba not installed. Chinese text processing will be limited.")

# 英文处理
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import PorterStemmer
except ImportError:
    nltk = None
    print("Warning: nltk not installed. English text processing will be limited.")

# 数值计算
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from my_utils.log_recording import Logging
from rag_types import SearchResult, DocumentChunk


class SearchMode(Enum):
    """搜索模式枚举"""
    VECTOR_ONLY = "vector_only"
    KEYWORD_ONLY = "keyword_only"
    HYBRID = "hybrid"
    ADAPTIVE = "adaptive"


class RerankingMethod(Enum):
    """重排序方法枚举"""
    NONE = "none"
    RRF = "rrf"  # Reciprocal Rank Fusion
    LINEAR_COMBINATION = "linear"
    LEARNED_SPARSE = "learned_sparse"


@dataclass
class SearchConfig:
    """搜索配置"""
    # 基础配置
    top_k: int = 10
    similarity_threshold: float = 0.7
    enable_cache: bool = True
    cache_ttl: int = 3600

    # 向量搜索配置
    vector_weight: float = 0.7
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # 关键词搜索配置
    keyword_weight: float = 0.3
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    min_keyword_length: int = 2
    max_keyword_length: int = 20

    # 混合搜索配置
    reranking_method: RerankingMethod = RerankingMethod.RRF
    rrf_k: int = 60  # RRF参数
    enable_query_expansion: bool = False
    max_expanded_terms: int = 5

    # 性能配置
    max_cache_size: int = 1000
    enable_fuzzy_search: bool = True
    fuzzy_threshold: float = 0.8


class TextProcessor(Logging):
    """文本处理器"""

    def __init__(self, language: str = "auto"):
        super().__init__()
        self.language = language
        self.chinese_stopwords = self._load_chinese_stopwords()
        self.english_stopwords = self._load_english_stopwords()
        self.stemmer = PorterStemmer() if nltk else None

    def _load_chinese_stopwords(self) -> set:
        """加载中文停用词"""
        default_stopwords = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
            '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
            '自己', '这样', '对', '那', '什么', '可以', '还', '他', '那么', '这', '来',
            '因为', '所以', '但是', '如果', '这个', '那个', '怎么', '为什么', '怎样'
        }

        # 尝试从文件加载更完整的停用词表
        try:
            with open('chinese_stopwords.txt', 'r', encoding='utf-8') as f:
                file_stopwords = set(line.strip() for line in f if line.strip())
                return default_stopwords.union(file_stopwords)
        except FileNotFoundError:
            self.log_debug("未找到中文停用词文件，使用默认停用词")
            return default_stopwords

    def _load_english_stopwords(self) -> set:
        """加载英文停用词"""
        default_stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i', 'you',
            'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'
        }

        if nltk:
            try:
                nltk_stopwords = set(stopwords.words('english'))
                return default_stopwords.union(nltk_stopwords)
            except LookupError:
                self.log_debug("NLTK停用词数据未下载，使用默认停用词")

        return default_stopwords

    def detect_language(self, text: str) -> str:
        """检测文本语言"""
        if not text:
            return "unknown"

        # 简单的语言检测：检查中文字符比例
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        total_chars = len(text)

        if chinese_chars / total_chars > 0.3:
            return "chinese"
        elif re.search(r'[a-zA-Z]', text):
            return "english"
        else:
            return "unknown"

    async def tokenize(self, text: str, language: Optional[str] = None) -> List[str]:
        """分词"""
        if not text:
            return []

        language = language or (self.language if self.language != "auto" else self.detect_language(text))

        loop = asyncio.get_running_loop()

        if language == "chinese":
            return await loop.run_in_executor(None, self._tokenize_chinese, text)
        elif language == "english":
            return await loop.run_in_executor(None, self._tokenize_english, text)
        else:
            # 混合语言或未知语言
            return await loop.run_in_executor(None, self._tokenize_mixed, text)

    def _tokenize_chinese(self, text: str) -> List[str]:
        """中文分词"""
        # 使用jieba分词
        words = list(jieba.cut(text, cut_all=False))

        # 过滤停用词和短词
        filtered_words = []
        for word in words:
            word = word.strip()
            if (len(word) >= 2 and
                    word not in self.chinese_stopwords and
                    not word.isspace() and
                    not re.match(r'^[^\w\s]+$', word)):  # 过滤纯标点
                filtered_words.append(word)

        return filtered_words

    def _tokenize_english(self, text: str) -> List[str]:
        """英文分词"""
        # 转小写
        text = text.lower()

        if nltk:
            try:
                words = word_tokenize(text)
            except LookupError:
                words = re.findall(r'\b\w+\b', text)
        else:
            words = re.findall(r'\b\w+\b', text)

        # 过滤停用词和短词，词干提取
        filtered_words = []
        for word in words:
            if (len(word) >= 2 and
                    word not in self.english_stopwords and
                    word.isalpha()):
                # 词干提取
                if self.stemmer:
                    word = self.stemmer.stem(word)
                filtered_words.append(word)

        return filtered_words

    def _tokenize_mixed(self, text: str) -> List[str]:
        """混合语言分词"""
        # 分离中文和英文部分
        chinese_parts = re.findall(r'[\u4e00-\u9fff]+', text)
        english_parts = re.findall(r'[a-zA-Z]+', text)

        tokens = []

        # 处理中文部分
        for part in chinese_parts:
            tokens.extend(self._tokenize_chinese(part))

        # 处理英文部分
        english_text = ' '.join(english_parts)
        if english_text:
            tokens.extend(self._tokenize_english(english_text))

        return tokens

    async def extract_keywords(self, text: str, max_keywords: int = 10) -> List[Tuple[str, float]]:
        """提取关键词"""
        if not text:
            return []

        language = self.detect_language(text)

        if language == "chinese" and jieba:
            # 使用jieba的TF-IDF提取关键词
            loop = asyncio.get_running_loop()
            keywords = await loop.run_in_executor(
                None,
                lambda: jieba.analyse.extract_tags(text, topK=max_keywords, withWeight=True)
            )
            return keywords
        else:
            # 使用简单的TF-IDF
            tokens = await self.tokenize(text)
            if not tokens:
                return []

            # 计算词频
            word_freq = Counter(tokens)
            total_words = len(tokens)

            # 简单的TF-IDF计算（这里IDF简化为log(总词数/词频)）
            keywords = []
            for word, freq in word_freq.most_common(max_keywords):
                tf = freq / total_words
                idf = math.log(total_words / freq)
                score = tf * idf
                keywords.append((word, score))

            return keywords


class BaseSearcher(ABC, Logging):
    """搜索器基类"""

    def __init__(self, config: SearchConfig):
        super().__init__()
        self.config = config
        self._search_cache: Dict[str, Tuple[List[SearchResult], float]] = {}
        self._stats: Dict[str, any] = {
            "searches_performed": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "avg_search_time": 0.0
        }
        self.text_processor = TextProcessor()

    def _get_cache_key(self, query: str, top_k: int, filter_metadata: Optional[Dict[str, Any]]) -> str:
        """生成缓存键"""
        cache_data = {
            "query": query,
            "top_k": top_k,
            "filter": filter_metadata,
            "type": self.__class__.__name__
        }
        cache_str = json.dumps(cache_data, sort_keys=True)
        return hashlib.md5(cache_str.encode()).hexdigest()

    def _update_cache(self, cache_key: str, results: List[SearchResult]) -> None:
        """更新缓存"""
        if not self.config.enable_cache:
            return

        # 限制缓存大小
        if len(self._search_cache) >= self.config.max_cache_size:
            # 删除最旧的缓存项
            oldest_key = min(self._search_cache.keys(),
                             key=lambda k: self._search_cache[k][1])
            del self._search_cache[oldest_key]

        self._search_cache[cache_key] = (results, time.time())

    def _get_cached_results(self, cache_key: str) -> Optional[List[SearchResult]]:
        """获取缓存结果"""
        if not self.config.enable_cache or cache_key not in self._search_cache:
            self._stats["cache_misses"] += 1
            return None

        results, cache_time = self._search_cache[cache_key]
        if time.time() - cache_time > self.config.cache_ttl:
            del self._search_cache[cache_key]
            self._stats["cache_misses"] += 1
            return None

        self._stats["cache_hits"] += 1
        return results

    @abstractmethod
    async def search(
            self,
            query: str,
            top_k: Optional[int] = None,
            filter_metadata: Optional[Dict[str, Any]] = None,
            **kwargs
    ) -> List[SearchResult]:
        """搜索接口"""
        pass

    def get_stats(self) -> Dict[str, Any]:
        """获取搜索统计信息"""
        return self._stats.copy()

    def clear_cache(self) -> None:
        """清除缓存"""
        self._search_cache.clear()
        self.log_info("搜索缓存已清除")


class VectorSearcher(BaseSearcher):
    """向量搜索器"""

    def __init__(self, vector_store, embedding_model, config: SearchConfig):
        super().__init__(config)
        self.vector_store = vector_store
        self.embedding_model = embedding_model

    async def search(
            self,
            query: str,
            top_k: Optional[int] = None,
            filter_metadata: Optional[Dict[str, Any]] = None,
            use_cache: bool = True,
            **kwargs
    ) -> List[SearchResult]:
        """向量搜索"""
        top_k = top_k or self.config.top_k

        # 检查缓存
        cache_key = self._get_cache_key(query, top_k, filter_metadata)
        if use_cache:
            cached_results = self._get_cached_results(cache_key)
            if cached_results is not None:
                self.log_debug("使用向量搜索缓存结果")
                return cached_results

        start_time = time.time()

        try:
            # 生成查询嵌入
            query_embedding = await self.embedding_model.embed_text(query)

            # 搜索向量数据库
            raw_results = await self.vector_store.search(
                query_embedding, top_k * 2, filter_metadata  # 获取更多结果用于过滤
            )

            # 过滤低相似度结果
            filtered_results = [
                (chunk, score) for chunk, score in raw_results
                if score >= self.config.similarity_threshold
            ]

            # 创建搜索结果对象
            search_results = [
                SearchResult(chunk=chunk, score=score, rank=i + 1, search_type="vector")
                for i, (chunk, score) in enumerate(filtered_results[:top_k])
            ]

            # 更新缓存
            if use_cache:
                self._update_cache(cache_key, search_results)

            # 更新统计
            search_time = time.time() - start_time
            self._stats["searches_performed"] += 1
            self._stats["avg_search_time"] = (
                    (self._stats["avg_search_time"] * (self._stats["searches_performed"] - 1) + search_time) /
                    self._stats["searches_performed"]
            )

            self.log_info(f"向量搜索完成: 查询='{query}', 返回 {len(search_results)} 个结果, 耗时 {search_time:.3f}s")
            return search_results

        except Exception as e:
            self.log_error(f"向量搜索失败: {e}")
            return []


class KeywordSearcher(BaseSearcher):
    """关键词搜索器 - 基于BM25算法"""

    def __init__(self, chunks: Dict[str, DocumentChunk], config: SearchConfig):
        super().__init__(config)
        self.chunks = chunks
        self.chunk_texts = {chunk_id: chunk.content for chunk_id, chunk in chunks.items()}

        # BM25参数
        self.k1 = config.bm25_k1
        self.b = config.bm25_b

        # 索引相关
        self.inverted_index: Dict[str, List[Tuple[str, int]]] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.avg_doc_length: float = 0.0
        self.doc_frequencies: Dict[str, int] = {}
        self.total_docs: int = 0

        # 异步初始化标志
        self._initialized = False
        self._init_lock = asyncio.Lock()

    async def _ensure_initialized(self):
        """确保索引已初始化"""
        if self._initialized:
            return

        async with self._init_lock:
            if self._initialized:
                return
            await self._build_index()
            self._initialized = True

    async def _build_index(self):
        """构建倒排索引"""
        self.log_info("开始构建关键词搜索索引...")
        start_time = time.time()

        self.total_docs = len(self.chunks)
        if self.total_docs == 0:
            self.log_warning("没有文档可以索引")
            return

        # 第一遍：分词和统计
        all_terms = set()
        doc_term_freqs = {}
        total_length = 0

        for chunk_id, chunk in self.chunks.items():
            # 分词
            terms = await self.text_processor.tokenize(chunk.content)

            # 统计词频
            term_freq = Counter(terms)
            doc_term_freqs[chunk_id] = term_freq

            # 记录文档长度
            doc_length = len(terms)
            self.doc_lengths[chunk_id] = doc_length
            total_length += doc_length

            # 收集所有词汇
            all_terms.update(terms)

        # 计算平均文档长度
        self.avg_doc_length = total_length / self.total_docs if self.total_docs > 0 else 0

        # 第二遍：构建倒排索引和计算文档频率
        for term in all_terms:
            posting_list = []
            doc_count = 0

            for chunk_id, term_freq in doc_term_freqs.items():
                if term in term_freq:
                    posting_list.append((chunk_id, term_freq[term]))
                    doc_count += 1

            if posting_list:
                self.inverted_index[term] = posting_list
                self.doc_frequencies[term] = doc_count

        build_time = time.time() - start_time
        self.log_info(f"关键词索引构建完成: {len(all_terms)}个词汇, {self.total_docs}个文档, 耗时 {build_time:.2f}s")

    def _calculate_bm25_score(self, term: str, chunk_id: str, term_freq: int) -> float:
        """计算BM25分数"""
        # IDF计算
        df = self.doc_frequencies.get(term, 0)
        if df == 0:
            return 0.0

        idf = math.log((self.total_docs - df + 0.5) / (df + 0.5))

        # TF计算
        doc_length = self.doc_lengths.get(chunk_id, 0)
        tf_component = (term_freq * (self.k1 + 1)) / (
                term_freq + self.k1 * (1 - self.b + self.b * doc_length / self.avg_doc_length)
        )

        return idf * tf_component

    async def search(
            self,
            query: str,
            top_k: Optional[int] = None,
            filter_metadata: Optional[Dict[str, Any]] = None,
            use_cache: bool = True,
            **kwargs
    ) -> List[SearchResult]:
        """BM25关键词搜索"""
        await self._ensure_initialized()

        top_k = top_k or self.config.top_k

        # 检查缓存
        cache_key = self._get_cache_key(query, top_k, filter_metadata)
        if use_cache:
            cached_results = self._get_cached_results(cache_key)
            if cached_results is not None:
                self.log_debug("使用关键词搜索缓存结果")
                return cached_results

        start_time = time.time()

        try:
            # 查询分词
            query_terms = await self.text_processor.tokenize(query)
            if not query_terms:
                self.log_warning(f"查询分词后为空: {query}")
                return []

            # 计算BM25分数
            doc_scores = defaultdict(float)

            for term in query_terms:
                if term in self.inverted_index:
                    for chunk_id, term_freq in self.inverted_index[term]:
                        # 应用元数据过滤
                        if filter_metadata:
                            chunk = self.chunks.get(chunk_id)
                            if chunk and not self._match_metadata_filter(chunk.metadata, filter_metadata):
                                continue

                        score = self._calculate_bm25_score(term, chunk_id, term_freq)
                        doc_scores[chunk_id] += score

            # 排序结果
            sorted_results = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

            # 创建搜索结果对象
            search_results = []
            for rank, (chunk_id, score) in enumerate(sorted_results):
                chunk = self.chunks.get(chunk_id)
                if chunk:
                    search_result = SearchResult(
                        chunk=chunk,
                        score=score,
                        rank=rank + 1,
                        search_type="keyword"
                    )
                    search_results.append(search_result)

            # 更新缓存
            if use_cache:
                self._update_cache(cache_key, search_results)

            # 更新统计
            search_time = time.time() - start_time
            self._stats["searches_performed"] += 1
            self._stats["avg_search_time"] = (
                    (self._stats["avg_search_time"] * (self._stats["searches_performed"] - 1) + search_time) /
                    self._stats["searches_performed"]
            )

            self.log_info(f"关键词搜索完成: 查询='{query}', 返回 {len(search_results)} 个结果, 耗时 {search_time:.3f}s")
            return search_results

        except Exception as e:
            self.log_error(f"关键词搜索失败: {e}")
            return []

    def _match_metadata_filter(self, metadata: Dict[str, Any], filter_metadata: Dict[str, Any]) -> bool:
        """检查元数据是否匹配过滤条件"""
        for key, value in filter_metadata.items():
            if key not in metadata:
                return False
            if isinstance(value, list):
                if metadata[key] not in value:
                    return False
            else:
                if metadata[key] != value:
                    return False
        return True

    async def get_term_stats(self, term: str) -> Dict[str, Any]:
        """获取词汇统计信息"""
        await self._ensure_initialized()

        if term not in self.inverted_index:
            return {"term": term, "exists": False}

        posting_list = self.inverted_index[term]
        doc_freq = self.doc_frequencies[term]
        total_freq = sum(freq for _, freq in posting_list)

        return {
            "term": term,
            "exists": True,
            "document_frequency": doc_freq,
            "total_frequency": total_freq,
            "documents": len(posting_list),
            "idf": math.log((self.total_docs - doc_freq + 0.5) / (doc_freq + 0.5))
        }


class FuzzySearcher(BaseSearcher):
    """模糊搜索器"""

    def __init__(self, chunks: Dict[str, DocumentChunk], config: SearchConfig):
        super().__init__(config)
        self.chunks = chunks
        self.chunk_texts = {chunk_id: chunk.content for chunk_id, chunk in chunks.items()}

    async def search(
            self,
            query: str,
            top_k: Optional[int] = None,
            filter_metadata: Optional[Dict[str, Any]] = None,
            use_cache: bool = True,
            **kwargs
    ) -> List[SearchResult]:
        """模糊搜索"""
        if not self.config.enable_fuzzy_search:
            return []

        top_k = top_k or self.config.top_k

        # 检查缓存
        cache_key = self._get_cache_key(query, top_k, filter_metadata)
        if use_cache:
            cached_results = self._get_cached_results(cache_key)
            if cached_results is not None:
                return cached_results

        start_time = time.time()

        try:
            # 使用编辑距离进行模糊匹配
            query_lower = query.lower()
            results = []

            for chunk_id, chunk in self.chunks.items():
                # 应用元数据过滤
                if filter_metadata and not self._match_metadata_filter(chunk.metadata, filter_metadata):
                    continue

                # 计算模糊匹配分数
                content_lower = chunk.content.lower()
                score = self._calculate_fuzzy_score(query_lower, content_lower)

                if score >= self.config.fuzzy_threshold:
                    results.append((chunk, score))

            # 排序并限制结果数量
            results.sort(key=lambda x: x[1], reverse=True)
            results = results[:top_k]

            # 创建搜索结果对象
            search_results = [
                SearchResult(chunk=chunk, score=score, rank=i + 1, search_type="fuzzy")
                for i, (chunk, score) in enumerate(results)
            ]

            # 更新缓存
            if use_cache:
                self._update_cache(cache_key, search_results)

            search_time = time.time() - start_time
            self._stats["searches_performed"] += 1
            self.log_info(f"模糊搜索完成: 返回 {len(search_results)} 个结果, 耗时 {search_time:.3f}s")

            return search_results

        except Exception as e:
            self.log_error(f"模糊搜索失败: {e}")
            return []

    def _calculate_fuzzy_score(self, query: str, content: str) -> float:
        """计算模糊匹配分数"""
        # 使用简单的子串匹配和编辑距离
        if query in content:
            return 1.0

        # 计算最长公共子序列长度
        lcs_length = self._longest_common_subsequence(query, content)
        return lcs_length / max(len(query), 1)

    def _longest_common_subsequence(self, s1: str, s2: str) -> int:
        """计算最长公共子序列长度"""
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i - 1] == s2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

        return dp[m][n]

    def _match_metadata_filter(self, metadata: Dict[str, Any], filter_metadata: Dict[str, Any]) -> bool:
        """检查元数据是否匹配过滤条件"""
        for key, value in filter_metadata.items():
            if key not in metadata:
                return False
            if isinstance(value, list):
                if metadata[key] not in value:
                    return False
            else:
                if metadata[key] != value:
                    return False
        return True


class HybridSearcher(BaseSearcher):
    """混合搜索器 - 结合向量搜索和关键词搜索"""

    def __init__(
            self,
            vector_searcher: VectorSearcher,
            keyword_searcher: KeywordSearcher,
            config: SearchConfig,
            fuzzy_searcher: Optional[FuzzySearcher] = None
    ):
        super().__init__(config)
        self.vector_searcher = vector_searcher
        self.keyword_searcher = keyword_searcher
        self.fuzzy_searcher = fuzzy_searcher

    async def search(
            self,
            query: str,
            top_k: Optional[int] = None,
            filter_metadata: Optional[Dict[str, Any]] = None,
            search_mode: SearchMode = SearchMode.HYBRID,
            use_cache: bool = True,
            **kwargs
    ) -> List[SearchResult]:
        """混合搜索"""
        top_k = top_k or self.config.top_k

        # 检查缓存
        cache_key = self._get_cache_key(f"{query}_{search_mode.value}", top_k, filter_metadata)
        if use_cache:
            cached_results = self._get_cached_results(cache_key)
            if cached_results is not None:
                self.log_debug("使用混合搜索缓存结果")
                return cached_results

        start_time = time.time()

        try:
            if search_mode == SearchMode.VECTOR_ONLY:
                results = await self.vector_searcher.search(query, top_k, filter_metadata, use_cache=False)
            elif search_mode == SearchMode.KEYWORD_ONLY:
                results = await self.keyword_searcher.search(query, top_k, filter_metadata, use_cache=False)
            elif search_mode == SearchMode.ADAPTIVE:
                results = await self._adaptive_search(query, top_k, filter_metadata)
            else:  # HYBRID
                results = await self._hybrid_search(query, top_k, filter_metadata)

            # 更新缓存
            if use_cache:
                self._update_cache(cache_key, results)

            search_time = time.time() - start_time
            self._stats["searches_performed"] += 1
            self._stats["avg_search_time"] = (
                    (self._stats["avg_search_time"] * (self._stats["searches_performed"] - 1) + search_time) /
                    self._stats["searches_performed"]
            )

            self.log_info(
                f"混合搜索完成: 模式={search_mode.value}, 返回 {len(results)} 个结果, 耗时 {search_time:.3f}s")
            return results

        except Exception as e:
            self.log_error(f"混合搜索失败: {e}")
            return []

    async def _hybrid_search(
            self,
            query: str,
            top_k: int,
            filter_metadata: Optional[Dict[str, Any]]
    ) -> List[SearchResult]:
        """执行混合搜索"""
        # 并发执行向量搜索和关键词搜索
        search_tasks = [
            self.vector_searcher.search(query, top_k * 2, filter_metadata, use_cache=False),
            self.keyword_searcher.search(query, top_k * 2, filter_metadata, use_cache=False)
        ]

        # 如果启用模糊搜索，也加入
        if self.fuzzy_searcher and self.config.enable_fuzzy_search:
            search_tasks.append(
                self.fuzzy_searcher.search(query, top_k, filter_metadata, use_cache=False)
            )

        search_results = await asyncio.gather(*search_tasks, return_exceptions=True)

        # 处理搜索结果
        vector_results = search_results[0] if not isinstance(search_results[0], Exception) else []
        keyword_results = search_results[1] if not isinstance(search_results[1], Exception) else []
        fuzzy_results = (search_results[2] if len(search_results) > 2 and
                                              not isinstance(search_results[2], Exception) else [])

        # 合并和重排序结果
        if self.config.reranking_method == RerankingMethod.RRF:
            combined_results = self._reciprocal_rank_fusion(
                [vector_results, keyword_results, fuzzy_results], top_k
            )
        elif self.config.reranking_method == RerankingMethod.LINEAR_COMBINATION:
            combined_results = self._linear_combination(
                vector_results, keyword_results, fuzzy_results, top_k
            )
        else:
            combined_results = self._simple_merge(
                vector_results, keyword_results, fuzzy_results, top_k
            )

        return combined_results

    async def _adaptive_search(
            self,
            query: str,
            top_k: int,
            filter_metadata: Optional[Dict[str, Any]]
    ) -> List[SearchResult]:
        """自适应搜索 - 根据查询特征选择最佳搜索策略"""

        # 分析查询特征
        query_analysis = await self._analyze_query(query)

        # 根据查询特征选择搜索策略
        if query_analysis["is_semantic_heavy"]:
            # 语义查询偏重向量搜索
            vector_weight = 0.8
            keyword_weight = 0.2
        elif query_analysis["has_specific_terms"]:
            # 具体词汇偏重关键词搜索
            vector_weight = 0.3
            keyword_weight = 0.7
        else:
            # 平衡搜索
            vector_weight = self.config.vector_weight
            keyword_weight = self.config.keyword_weight

        # 执行搜索
        vector_results = await self.vector_searcher.search(query, top_k * 2, filter_metadata, use_cache=False)
        keyword_results = await self.keyword_searcher.search(query, top_k * 2, filter_metadata, use_cache=False)

        # 使用动态权重进行线性组合
        combined_results = self._weighted_linear_combination(
            vector_results, keyword_results, vector_weight, keyword_weight, top_k
        )

        return combined_results

    async def _analyze_query(self, query: str) -> Dict[str, Any]:
        """分析查询特征"""
        # 分词
        tokens = await self.text_processor.tokenize(query)

        # 提取关键词
        keywords = await self.text_processor.extract_keywords(query, max_keywords=5)

        # 特征分析
        analysis = {
            "token_count": len(tokens),
            "unique_tokens": len(set(tokens)),
            "has_specific_terms": len(keywords) > 0,
            "is_semantic_heavy": len(tokens) > 5 and len(set(tokens)) / len(tokens) > 0.7,
            "query_length": len(query),
            "language": self.text_processor.detect_language(query),
            "keywords": keywords
        }

        return analysis

    def _reciprocal_rank_fusion(
            self,
            result_lists: List[List[SearchResult]],
            top_k: int
    ) -> List[SearchResult]:
        """倒数排名融合 (Reciprocal Rank Fusion)"""
        chunk_scores = defaultdict(float)
        chunk_results = {}  # 存储chunk_id到SearchResult的映射

        for result_list in result_lists:
            if not result_list:
                continue

            for rank, result in enumerate(result_list, 1):
                chunk_id = result.chunk.chunk_id
                score = 1.0 / (self.config.rrf_k + rank)
                chunk_scores[chunk_id] += score

                # 保存SearchResult对象
                if chunk_id not in chunk_results:
                    chunk_results[chunk_id] = result

        # 排序并返回top_k结果
        sorted_chunks = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        final_results = []
        for rank, (chunk_id, score) in enumerate(sorted_chunks, 1):
            result = chunk_results[chunk_id]
            # 创建新的SearchResult对象，更新分数和排名
            final_result = SearchResult(
                chunk=result.chunk,
                score=score,
                rank=rank,
                search_type="hybrid_rrf"
            )
            final_results.append(final_result)

        return final_results

    def _linear_combination(
            self,
            vector_results: List[SearchResult],
            keyword_results: List[SearchResult],
            fuzzy_results: List[SearchResult],
            top_k: int
    ) -> List[SearchResult]:
        """线性组合"""
        return self._weighted_linear_combination(
            vector_results, keyword_results,
            self.config.vector_weight, self.config.keyword_weight, top_k,
            fuzzy_results
        )

    def _weighted_linear_combination(
            self,
            vector_results: List[SearchResult],
            keyword_results: List[SearchResult],
            vector_weight: float,
            keyword_weight: float,
            top_k: int,
            fuzzy_results: Optional[List[SearchResult]] = None
    ) -> List[SearchResult]:
        """加权线性组合"""
        chunk_scores = defaultdict(float)
        chunk_results = {}

        # 归一化权重
        total_weight = vector_weight + keyword_weight
        if fuzzy_results:
            total_weight += 0.1  # 模糊搜索权重较低

        vector_weight /= total_weight
        keyword_weight /= total_weight
        fuzzy_weight = 0.1 / total_weight if fuzzy_results else 0

        # 处理向量搜索结果
        max_vector_score = max((r.score for r in vector_results), default=1.0)
        for result in vector_results:
            chunk_id = result.chunk.chunk_id
            normalized_score = result.score / max_vector_score
            chunk_scores[chunk_id] += vector_weight * normalized_score

            if chunk_id not in chunk_results:
                chunk_results[chunk_id] = result

        # 处理关键词搜索结果
        max_keyword_score = max((r.score for r in keyword_results), default=1.0)
        for result in keyword_results:
            chunk_id = result.chunk.chunk_id
            normalized_score = result.score / max_keyword_score
            chunk_scores[chunk_id] += keyword_weight * normalized_score

            if chunk_id not in chunk_results:
                chunk_results[chunk_id] = result

        # 处理模糊搜索结果
        if fuzzy_results:
            max_fuzzy_score = max((r.score for r in fuzzy_results), default=1.0)
            for result in fuzzy_results:
                chunk_id = result.chunk.chunk_id
                normalized_score = result.score / max_fuzzy_score
                chunk_scores[chunk_id] += fuzzy_weight * normalized_score

                if chunk_id not in chunk_results:
                    chunk_results[chunk_id] = result

        # 排序并返回结果
        sorted_chunks = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        final_results = []
        for rank, (chunk_id, score) in enumerate(sorted_chunks, 1):
            result = chunk_results[chunk_id]
            final_result = SearchResult(
                chunk=result.chunk,
                score=score,
                rank=rank,
                search_type="hybrid_linear"
            )
            final_results.append(final_result)

        return final_results

    def _simple_merge(
            self,
            vector_results: List[SearchResult],
            keyword_results: List[SearchResult],
            fuzzy_results: List[SearchResult],
            top_k: int
    ) -> List[SearchResult]:
        """简单合并去重"""
        seen_chunks = set()
        merged_results = []

        # 合并所有结果
        all_results = vector_results + keyword_results + (fuzzy_results or [])

        # 按分数排序
        all_results.sort(key=lambda x: x.score, reverse=True)

        # 去重并限制数量
        for result in all_results:
            chunk_id = result.chunk.chunk_id
            if chunk_id not in seen_chunks:
                seen_chunks.add(chunk_id)
                merged_results.append(result)
                if len(merged_results) >= top_k:
                    break

        # 重新分配排名
        for i, result in enumerate(merged_results):
            result.rank = i + 1
            result.search_type = "hybrid_simple"

        return merged_results

    async def explain_search(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """解释搜索结果 - 用于调试和分析"""
        # 分析查询
        query_analysis = await self._analyze_query(query)

        # 执行各种搜索
        vector_results = await self.vector_searcher.search(query, top_k, use_cache=False)
        keyword_results = await self.keyword_searcher.search(query, top_k, use_cache=False)
        hybrid_results = await self.search(query, top_k, use_cache=False)

        explanation = {
            "query": query,
            "query_analysis": query_analysis,
            "search_results": {
                "vector": [
                    {
                        "chunk_id": r.chunk.chunk_id,
                        "score": r.score,
                        "rank": r.rank,
                        "content_preview": r.chunk.content[:100] + "..."
                    } for r in vector_results
                ],
                "keyword": [
                    {
                        "chunk_id": r.chunk.chunk_id,
                        "score": r.score,
                        "rank": r.rank,
                        "content_preview": r.chunk.content[:100] + "..."
                    } for r in keyword_results
                ],
                "hybrid": [
                    {
                        "chunk_id": r.chunk.chunk_id,
                        "score": r.score,
                        "rank": r.rank,
                        "search_type": r.search_type,
                        "content_preview": r.chunk.content[:100] + "..."
                    } for r in hybrid_results
                ]
            },
            "stats": {
                "vector_searcher": self.vector_searcher.get_stats(),
                "keyword_searcher": self.keyword_searcher.get_stats(),
                "hybrid_searcher": self.get_stats()
            }
        }

        return explanation


# 工厂函数
def create_hybrid_searcher(
        vector_store,
        embedding_model,
        chunks: Dict[str, DocumentChunk],
        config: Optional[SearchConfig] = None
) -> HybridSearcher:
    """创建混合搜索器"""

    if config is None:
        config = SearchConfig()

    # 创建各个搜索器
    vector_searcher = VectorSearcher(vector_store, embedding_model, config)
    keyword_searcher = KeywordSearcher(chunks, config)
    fuzzy_searcher = FuzzySearcher(chunks, config) if config.enable_fuzzy_search else None

    return HybridSearcher(vector_searcher, keyword_searcher, config, fuzzy_searcher)


# 使用示例
async def example_usage():
    """使用示例"""
    from rag_types import DocumentChunk

    # 模拟数据
    chunks = {
        "chunk1": DocumentChunk(
            content="人工智能是计算机科学的一个分支",
            chunk_id="chunk1",
            doc_id="doc1",
            metadata={"topic": "AI"}
        ),
        "chunk2": DocumentChunk(
            content="机器学习是人工智能的重要组成部分",
            chunk_id="chunk2",
            doc_id="doc1",
            metadata={"topic": "ML"}
        )
    }

    # 创建配置
    config = SearchConfig(
        top_k=5,
        vector_weight=0.7,
        keyword_weight=0.3,
        reranking_method=RerankingMethod.RRF
    )

    # 创建关键词搜索器进行测试
    keyword_searcher = KeywordSearcher(chunks, config)

    # 执行搜索
    results = await keyword_searcher.search("人工智能机器学习")

    print("搜索结果:")
    for result in results:
        print(f"排名: {result.rank}, 分数: {result.score:.3f}")
        print(f"内容: {result.chunk.content}")
        print("---")


if __name__ == "__main__":
    asyncio.run(example_usage())
