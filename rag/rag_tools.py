"""RAG系统工具和实用函数"""

import asyncio
import json
import time
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime, timedelta

from rag_system import RAGSystem, SearchResult, Document, DocumentChunk


class RAGAnalyzer:
    """RAG系统分析工具"""

    def __init__(self, rag_system: RAGSystem):
        self.rag_system = rag_system

    async def analyze_document_similarity(
            self,
            doc_ids: List[str]
    ) -> Dict[str, Any]:
        """分析文档相似性"""
        # 实现文档间相似性分析
        pass

    async def analyze_query_performance(
            self,
            queries: List[str],
            iterations: int = 10
    ) -> Dict[str, Any]:
        """分析查询性能"""
        results = {
            "queries": [],
            "avg_response_time": 0.0,
            "min_response_time": float('inf'),
            "max_response_time": 0.0,
            "total_time": 0.0
        }

        total_time = 0.0

        for query in queries:
            query_times = []

            for _ in range(iterations):
                start_time = time.time()
                await self.rag_system.vector_search(query, use_cache=False)
                query_time = time.time() - start_time
                query_times.append(query_time)

            avg_time = sum(query_times) / len(query_times)
            min_time = min(query_times)
            max_time = max(query_times)

            results["queries"].append({
                "query": query,
                "avg_time": avg_time,
                "min_time": min_time,
                "max_time": max_time
            })

            total_time += avg_time
            results["min_response_time"] = min(results["min_response_time"], min_time)
            results["max_response_time"] = max(results["max_response_time"], max_time)

        results["avg_response_time"] = total_time / len(queries)
        results["total_time"] = total_time

        return results

    def generate_performance_report(self, results: Dict[str, Any]) -> str:
        """生成性能报告"""
        report = f"""
RAG系统性能分析报告
================

总体性能:
- 平均响应时间: {results['avg_response_time']:.4f}秒
- 最快响应时间: {results['min_response_time']:.4f}秒
- 最慢响应时间: {results['max_response_time']:.4f}秒
- 总测试时间: {results['total_time']:.4f}秒

详细查询性能:
"""

        for query_result in results['queries']:
            report += f"""
- 查询: "{query_result['query']}"
  平均时间: {query_result['avg_time']:.4f}秒
  最快时间: {query_result['min_time']:.4f}秒
  最慢时间: {query_result['max_time']:.4f}秒
"""

        return report


class RAGEvaluator:
    """RAG系统评估工具"""

    def __init__(self, rag_system: RAGSystem):
        self.rag_system = rag_system

    async def evaluate_retrieval_quality(
            self,
            test_cases: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """评估检索质量

        test_cases格式:
        [
            {
                "query": "查询文本",
                "expected_doc_ids": ["doc1", "doc2"],  # 期望检索到的文档ID
                "relevance_scores": [1.0, 0.8]  # 相关性分数
            }
        ]
        """

        total_precision = 0.0
        total_recall = 0.0
        total_f1 = 0.0
        total_ndcg = 0.0

        for test_case in test_cases:
            query = test_case["query"]
            expected_docs = set(test_case["expected_doc_ids"])

            # 执行搜索
            results = await self.rag_system.vector_search(query)
            retrieved_docs = set(result.chunk.doc_id for result in results)

            # 计算精确率和召回率
            intersection = retrieved_docs & expected_docs
            precision = len(intersection) / len(retrieved_docs) if retrieved_docs else 0.0
            recall = len(intersection) / len(expected_docs) if expected_docs else 0.0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            # 计算NDCG（简化版本）
            ndcg = self._calculate_ndcg(results, test_case.get("relevance_scores", []))

            total_precision += precision
            total_recall += recall
            total_f1 += f1
            total_ndcg += ndcg

        num_cases = len(test_cases)
        return {
            "precision": total_precision / num_cases,
            "recall": total_recall / num_cases,
            "f1_score": total_f1 / num_cases,
            "ndcg": total_ndcg / num_cases
        }

    def _calculate_ndcg(self, results: List[SearchResult], relevance_scores: List[float]) -> float:
        """计算NDCG分数（简化实现）"""
        if not results or not relevance_scores:
            return 0.0

        # 简化的NDCG计算
        dcg = 0.0
        for i, result in enumerate(results[:len(relevance_scores)]):
            if i < len(relevance_scores):
                dcg += relevance_scores[i] / (1 + i)  # 简化公式

        # 理想DCG
        sorted_scores = sorted(relevance_scores, reverse=True)
        idcg = sum(score / (1 + i) for i, score in enumerate(sorted_scores))

        return dcg / idcg if idcg > 0 else 0.0


class RAGBenchmark:
    """RAG系统基准测试"""

    def __init__(self):
        self.test_datasets = {
            "qa_pairs": [],
            "document_chunks": [],
            "queries": []
        }

    def load_test_dataset(self, dataset_path: str, dataset_type: str) -> None:
        """加载测试数据集"""
        data_path = Path(dataset_path)

        if not data_path.exists():
            raise FileNotFoundError(f"测试数据集不存在: {dataset_path}")

        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.test_datasets[dataset_type] = data

    async def run_comprehensive_benchmark(
            self,
            rag_system: RAGSystem
    ) -> Dict[str, Any]:
        """运行综合基准测试"""

        analyzer = RAGAnalyzer(rag_system)
        evaluator = RAGEvaluator(rag_system)

        # 性能测试
        performance_results = await analyzer.analyze_query_performance(
            self.test_datasets["queries"][:10]  # 限制查询数量
        )

        # 质量评估
        quality_results = await evaluator.evaluate_retrieval_quality
