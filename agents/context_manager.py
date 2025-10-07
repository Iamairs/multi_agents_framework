from typing import List, Dict, Optional, Any, TypedDict
from dataclasses import dataclass, field
from datetime import datetime
import json

class HistoryEntry(TypedDict):
    timestamp: str
    question: str
    query: str
    results: Dict[str, Any]

@dataclass
class DialogueContext:
    """对话上下文类"""
    history: List[Dict] = field(default_factory=list)
    last_query: Optional[str] = None
    last_result: Optional[Dict] = None
    mentioned_tables: List[str] = field(default_factory=list)
    current_focus: Optional[str] = None
    max_history_size: int = 10  # 限制历史记录数量

    def add_to_history(self, entry: Dict) -> None:
        """添加条目到历史记录，并保持历史记录大小在限制内"""
        self.history.append(entry)
        # 如果历史记录超出限制，删除最旧的记录
        while len(self.history) > self.max_history_size:
            self.history.pop(0)

class ContextManagerError(Exception):
    """上下文管理器错误基类"""
    pass

class ContextManager:
    """负责管理对话上下文"""

    def __init__(self, max_history_size: int = 10):
        if max_history_size <= 0:
            raise ContextManagerError("历史记录大小必须为正数")
        self.context = DialogueContext(max_history_size=max_history_size)

    def update_context(self,
                       question: str,
                       query: str,
                       results: Dict[str, Any],
                       tables: List[str]) -> None:
        """
        更新对话上下文

        Args:
            question: 用户提问
            query: 生成的查询
            results: 查询结果
            tables: 涉及到的表

        Raises:
            ContextManagerError: 如果更新上下文时出错
        """
        try:
            entry: HistoryEntry = {
                'timestamp': datetime.now().isoformat(),
                'question': question,
                'query': query,
                'results': results
            }

            if self.context.history is None:
                self.context.history = []

            self.context.history.append(entry)

            # 如果历史记录超出限制，删除最旧的记录
            while len(self.context.history) > self.context.max_history_size:
                self.context.history.pop(0)

            self.context.last_query = query
            self.context.last_result = results

            # 更新提及的表
            if not isinstance(tables, list):
                raise TypeError("tables 参数必须是列表类型")

            self.context.mentioned_tables = list(set(self.context.mentioned_tables + tables))
        except Exception as e:
            raise ContextManagerError(f"更新上下文时出错: {str(e)}")

    def get_context(self) -> DialogueContext:
        """获取当前上下文"""
        return self.context

    def reset_context(self) -> None:
        """重置上下文"""
        self.context = DialogueContext(max_history_size=self.context.max_history_size)

    def save_context(self, file_path: str) -> None:
        """将上下文保存到文件"""
        with open(file_path, 'w', encoding='utf-8') as f:
            # 将 dataclass 转换为字典
            context_dict = {
                'history': self.context.history,
                'last_query': self.context.last_query,
                'last_result': self.context.last_result,
                'mentioned_tables': self.context.mentioned_tables,
                'current_focus': self.context.current_focus,
                'max_history_size': self.context.max_history_size
            }
            json.dump(context_dict, f, ensure_ascii=False, indent=2)

    def load_context(self, file_path: str) -> None:
        """从文件加载上下文"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                context_dict = json.load(f)
                self.context = DialogueContext(
                    history=context_dict.get('history', []),
                    last_query=context_dict.get('last_query'),
                    last_result=context_dict.get('last_result'),
                    mentioned_tables=context_dict.get('mentioned_tables', []),
                    current_focus=context_dict.get('current_focus'),
                    max_history_size=context_dict.get('max_history_size', 10)
                )
        except (FileNotFoundError, json.JSONDecodeError) as e:
            raise ValueError(f"加载上下文文件失败: {e}")