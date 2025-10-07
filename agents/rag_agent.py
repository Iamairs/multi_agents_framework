
from typing import List, Dict, Any, Optional

from agents.base_agent import BaseAgent, TaskState
from my_utils.log_recording import Logging
from my_utils.llm_client import llm_chat, llm_chat_parallel
from rag.rag_system import RAGConfig, RAGSystem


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
