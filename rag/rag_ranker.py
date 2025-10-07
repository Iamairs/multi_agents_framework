class RerankingRAGSystem(RAGSystem):
    """带重排序的RAG系统"""

    def __init__(self, config: RAGConfig):
        super().__init__(config)
        # 可以集成专门的重排序模型
        self.reranker = None  # 如使用sentence-transformers的Cross-Encoder

    async def search_with_reranking(
            self,
            query: str,
            top_k: int = 5,
            rerank_top_k: int = 20  # 先获取更多候选，再重排序
    ) -> List[SearchResult]:
        """带重排序的搜索"""

        # 1. 初步检索获取更多候选
        initial_results = await self.search(query, top_k=rerank_top_k)

        if not initial_results:
            return []

        # 2. 使用更精确的模型重排序
        reranked_results = await self._rerank_results(query, initial_results)

        return reranked_results[:top_k]

    async def _rerank_results(
            self,
            query: str,
            results: List[SearchResult]
    ) -> List[SearchResult]:
        """重排序结果"""

        if self.reranker is None:
            # 如果没有专门的重排序模型，使用简单的语义相似度
            return await self._simple_rerank(query, results)

        # 使用专门的重排序模型
        pairs = [(query, result.chunk.content) for result in results]
        rerank_scores = self.reranker.predict(pairs)

        # 更新分数并重新排序
        for result, new_score in zip(results, rerank_scores):
            result.score = new_score

        results.sort(key=lambda x: x.score, reverse=True)

        # 更新排名
        for i, result in enumerate(results):
            result.rank = i + 1

        return results

    async def _simple_rerank(
            self,
            query: str,
            results: List[SearchResult]
    ) -> List[SearchResult]:
        """简单重排序（基于更多因素）"""

        for result in results:
            # 综合多个因素计算新分数
            original_score = result.score

            # 1. 文档新鲜度
            freshness_score = self._calculate_freshness_score(result.chunk)

            # 2. 文档权威性（基于元数据）
            authority_score = self._calculate_authority_score(result.chunk)

            # 3. 内容完整性
            completeness_score = self._calculate_completeness_score(result.chunk, query)

            # 综合分数
            result.score = (
                    original_score * 0.6 +
                    freshness_score * 0.1 +
                    authority_score * 0.2 +
                    completeness_score * 0.1
            )

        # 重新排序
        results.sort(key=lambda x: x.score, reverse=True)
        for i, result in enumerate(results):
            result.rank = i + 1

        return results

    def _calculate_freshness_score(self, chunk: DocumentChunk) -> float:
        """计算新鲜度分数"""
        # 基于文档创建时间等计算
        return 0.5  # 简化实现

    def _calculate_authority_score(self, chunk: DocumentChunk) -> float:
        """计算权威性分数"""
        # 基于文档来源、作者等计算
        metadata = chunk.metadata
        if metadata.get("source") == "official_doc":
            return 1.0
        elif metadata.get("source") == "wiki":
            return 0.8
        else:
            return 0.5

    def _calculate_completeness_score(self, chunk: DocumentChunk, query: str) -> float:
        """计算内容完整性分数"""
        # 检查chunk是否包含查询的完整答案
        chunk_words = set(chunk.content.lower().split())
        query_words = set(query.lower().split())

        # 简单的词汇覆盖率
        coverage = len(query_words & chunk_words) / len(query_words)
        return coverage