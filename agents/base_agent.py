import json
import time
import asyncio
from typing import Optional, Dict, Any, List, Union, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum

from sympy import false

from my_utils.log_recording import Logging
from my_utils.llm_client import llm_chat, llm_chat_parallel, OpenAIObject


class MessageRole(Enum):
    """消息角色枚举"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class TaskState(Enum):
    """任务状态枚举"""
    START = "start"
    PROCESSING = "processing"
    WAITING_TOOL = "waiting_tool"
    COMPLETED = "stop"
    ERROR = "error"
    TIMEOUT = "timeout"


@dataclass
class Message:
    """消息数据类"""
    role: MessageRole
    content: str
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict]] = None
    name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        result = {
            "role": self.role.value,
            "content": self.content
        }

        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        if self.name:
            result["name"] = self.name

        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Message':
        """从字典创建消息对象"""
        role = MessageRole(data["role"])
        return cls(
            role=role,
            content=data.get("content", ""),
            tool_call_id=data.get("tool_call_id", ""),
            tool_calls=data.get("tool_calls", []),
            name=data.get("name", "")
        )


@dataclass
class Task:
    """任务数据类"""
    task_id: str
    messages: List[Message] = field(default_factory=list)
    current_epoch: int = 0
    state: TaskState = TaskState.START
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def add_message(self, message: Message) -> None:
        """添加消息"""
        self.messages.append(message)

    def get_messages_dict(self) -> List[Dict[str, Any]]:
        """获取消息的字典格式列表"""
        return [msg.to_dict() for msg in self.messages]

    def get_last_assistant_message(self) -> Optional[Message]:
        """获取最后一条助手消息"""
        for message in reversed(self.messages):
            if message.role == MessageRole.ASSISTANT:
                return message
        return None


class MessageManager(Logging):
    """增强的消息管理器"""

    def __init__(self, messages: List[Dict[str, Any]] = None):
        super().__init__()
        self._messages: List[Message] = []

        if messages:
            for msg_dict in messages:
                try:
                    self.add_message_from_dict(msg_dict)
                except Exception as e:
                    self.log_error(f"初始化消息失败: {e}")

    @property
    def messages(self) -> List[Dict[str, Any]]:
        """返回消息的字典格式列表（向后兼容）"""
        return [msg.to_dict() for msg in self._messages]

    def add_message(self, role: MessageRole, content: str, **kwargs) -> None:
        """添加消息的通用方法"""
        message = Message(role=role, content=content, **kwargs)
        self._messages.append(message)
        self.log_debug(f"添加了{role.value}消息")

    def add_assistant_message(self, content: str, tool_calls: Optional[List[Dict]] = None) -> None:
        """添加助手消息"""
        self.add_message(MessageRole.ASSISTANT, content, tool_calls=tool_calls)

    def add_user_message(self, content: str) -> None:
        """添加用户消息"""
        self.add_message(MessageRole.USER, content)

    def add_system_message(self, content: str) -> None:
        """添加系统消息"""
        self.add_message(MessageRole.SYSTEM, content)

    def add_tool_message(self, tool_call_id: str, tool_name: str, content: str) -> None:
        """添加工具消息"""
        self.add_message(
            MessageRole.TOOL,
            content,
            tool_call_id=tool_call_id,
            name=tool_name
        )

    def add_message_from_dict(self, message_dict: Dict[str, Any]) -> None:
        """从字典添加消息"""
        try:
            message = Message.from_dict(message_dict)
            self._messages.append(message)
            self.log_debug(f"添加了{message.role.value}消息")
        except Exception as e:
            self.log_error(f"从字典添加消息失败: {e}")
            raise ValueError(f"无效的消息格式: {message_dict}")

    def get_last_assistant_content(self) -> str:
        """获取最后一条助手消息的内容"""
        for message in reversed(self._messages):
            if message.role == MessageRole.ASSISTANT:
                if message.content:
                    return message.content
                elif message.tool_calls:
                    # 如果没有文本内容但有工具调用，返回工具调用信息
                    tool_calls_str = []
                    for tc in message.tool_calls:
                        if isinstance(tc, dict) and tc.get('function'):
                            func = tc['function']
                            name = func.get('name', 'unknown_function')
                            args = func.get('arguments', '{}')
                            tool_calls_str.append(f"[{name}:{args}]")
                    return " ".join(tool_calls_str)
        return ""

    def get_message_count_by_role(self, role: MessageRole) -> int:
        """获取指定角色的消息数量"""
        return sum(1 for msg in self._messages if msg.role == role)

    def clear_messages(self) -> None:
        """清空所有消息"""
        self._messages.clear()
        self.log_debug("清空了所有消息")

    def get_recent_messages(self, count: int) -> List[Message]:
        """获取最近的N条消息"""
        return self._messages[-count:] if count > 0 else []

    def to_dict_list(self) -> List[Dict[str, Any]]:
        """转换为字典列表"""
        return self.messages


class ToolManager(Logging):
    """增强的工具管理器"""

    def __init__(self):
        super().__init__()
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._functions: Dict[str, Callable] = {}

    @property
    def tools(self) -> List[Dict[str, Any]]:
        """返回工具模式列表"""
        return [tool_info["schema"] for tool_info in self._tools.values()]

    def add_tool(self, tool_schema: Dict[str, Any], func: Callable) -> None:
        """添加工具"""
        try:
            function_info = tool_schema.get("function")
            if not function_info or "name" not in function_info:
                raise ValueError("工具模式必须包含 'function' 和 'name' 键")

            tool_name = function_info["name"]

            if tool_name in self._tools:
                self.log_warning(f"工具'{tool_name}'已存在，将被覆盖")

            self._tools[tool_name] = {
                "schema": tool_schema,
                "function": func,
                "added_at": time.time()
            }
            self._functions[tool_name] = func

            self.log_info(f"添加了工具: {tool_name}")

        except Exception as e:
            self.log_error(f"添加工具失败: {e}")
            raise

    def remove_tool(self, tool_name: str) -> bool:
        """移除工具"""
        if tool_name in self._tools:
            del self._tools[tool_name]
            del self._functions[tool_name]
            self.log_info(f"移除了工具: {tool_name}")
            return True
        return False

    def list_tools(self) -> List[str]:
        """列出所有工具名称"""
        tool_names = list(self._tools.keys())
        self.log_debug(f"当前可用工具: {tool_names}")
        return tool_names

    def get_tool_info(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """获取工具信息"""
        return self._tools.get(tool_name)

    def has_tool(self, tool_name: str) -> bool:
        """检查工具是否存在"""
        return tool_name in self._tools

    async def call_tool_async(self, name: str, **kwargs) -> Any:
        """异步调用工具"""
        if name not in self._functions:
            error_msg = f"工具函数'{name}'不存在"
            self.log_error(error_msg)
            raise ValueError(error_msg)

        try:
            func = self._functions[name]

            # 检查函数是否为协程函数
            if asyncio.iscoroutinefunction(func):
                result = await func(**kwargs)
            else:
                # 在线程池中执行同步函数
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(None, lambda: func(**kwargs))

            self.log_info(f"工具'{name}'执行完成")
            return result

        except Exception as e:
            self.log_error(f"调用工具'{name}'时出错: {e}")
            raise

    def call_tool(self, name: str, **kwargs) -> Any:
        """同步调用工具（向后兼容）"""
        if name not in self._functions:
            error_msg = f"工具函数'{name}'不存在"
            self.log_error(error_msg)
            raise ValueError(error_msg)

        try:
            result = self._functions[name](**kwargs)
            self.log_info(f"工具'{name}'的返回结果: {str(result)[:200]}...")
            return result
        except Exception as e:
            self.log_error(f"调用工具'{name}'时出错: {e}")
            raise


class TaskManager(Logging):
    """任务管理器"""

    def __init__(self):
        super().__init__()
        self._tasks: Dict[str, Task] = {}

    def create_task(self, task_id: str, initial_messages: List[Dict[str, Any]] = None) -> Task:
        """创建新任务"""
        if task_id in self._tasks:
            self.log_warning(f"任务ID '{task_id}' 已存在，将被覆盖")

        task = Task(task_id=task_id)

        if initial_messages:
            for msg_dict in initial_messages:
                try:
                    message = Message.from_dict(msg_dict)
                    task.add_message(message)
                except Exception as e:
                    self.log_error(f"添加初始消息失败: {e}")

        self._tasks[task_id] = task
        self.log_info(f"创建了任务: {task_id}")
        return task

    def get_task(self, task_id: str) -> Optional[Task]:
        """获取任务"""
        return self._tasks.get(task_id)

    def get_active_tasks(self) -> List[Task]:
        """获取所有活跃任务"""
        return [
            task for task in self._tasks.values()
            if task.state not in [TaskState.COMPLETED, TaskState.ERROR]
        ]

    def update_task_state(self, task_id: str, state: TaskState) -> bool:
        """更新任务状态"""
        if task_id in self._tasks:
            self._tasks[task_id].state = state
            self.log_debug(f"任务 {task_id} 状态更新为: {state.value}")
            return True
        return False

    def remove_task(self, task_id: str) -> bool:
        """移除任务"""
        if task_id in self._tasks:
            del self._tasks[task_id]
            self.log_info(f"移除了任务: {task_id}")
            return True
        return False

    def get_all_tasks(self) -> List[Task]:
        """获取所有任务"""
        return list(self._tasks.values())

    def clear_completed_tasks(self) -> int:
        """清理已完成的任务"""
        completed_tasks = [
            task_id for task_id, task in self._tasks.items()
            if task.state in [TaskState.COMPLETED, TaskState.ERROR]
        ]

        for task_id in completed_tasks:
            del self._tasks[task_id]

        self.log_info(f"清理了 {len(completed_tasks)} 个已完成的任务")
        return len(completed_tasks)


class BaseAgent(Logging):
    """增强的Agent基础类"""

    def __init__(self, max_epochs: int = 5, max_concurrency: int = 20):
        super().__init__()

        self.max_epochs = max_epochs
        self.max_concurrency = max_concurrency
        self.total_tokens = 0

        # 使用新的管理器
        self.tool_manager = ToolManager()
        self.task_manager = TaskManager()

        # 统计信息
        self._stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_tool_calls": 0,
            "start_time": time.time()
        }

    def _initialize_tools(self, tool_configs: List[Dict[str, Any]]) -> None:
        """初始化工具集"""
        for tool_config in tool_configs:
            try:
                tool_name = tool_config.get("name")
                tool_schema = tool_config.get("schema")
                tool_function = tool_config.get("function")

                if not all([tool_name, tool_schema, tool_function]):
                    self.log_warning(f"工具配置不完整: {tool_config}")
                    continue

                self.tool_manager.add_tool(tool_schema, tool_function)

            except Exception as e:
                self.log_error(f"初始化工具失败: {e}")

    async def run_loop(
            self,
            model_name: str = "gpt-3.5-turbo",
            user_inputs: List[str] = None,
            system_prompt: str = "",
            temperature: float = 0.01,
            tool_choice: str = 'auto',
            tool_configs: List[Dict[str, Any]] = None,
            max_wait_times: int = 600,
            **kwargs
    ) -> List[str]:
        """运行Agent主循环"""

        if not user_inputs:
            raise ValueError("必须提供用户输入")

        # 初始化工具
        if tool_configs:
            self._initialize_tools(tool_configs)

        # 创建任务
        tasks = []
        for idx, user_input in enumerate(user_inputs):
            task_id = f"task_{idx}_{int(time.time())}"

            initial_messages = []
            if system_prompt:
                initial_messages.append({
                    "role": MessageRole.SYSTEM.value,
                    "content": system_prompt
                })
            initial_messages.append({
                "role": MessageRole.USER.value,
                "content": user_input
            })

            task = self.task_manager.create_task(task_id, initial_messages)
            tasks.append(task)

        self.log_info(f"Agent开始处理 {len(tasks)} 个任务...")
        self._stats["start_time"] = time.time()

        # 主循环
        loop_count = 0
        max_loops = self.max_epochs

        while loop_count < max_loops:
            loop_count += 1
            active_tasks = self.task_manager.get_active_tasks()

            if not active_tasks:
                self.log_info("所有任务均已完成")
                break

            self.log_info(f"第 {loop_count} 轮循环，处理 {len(active_tasks)} 个活跃任务")

            try:
                await self._process_tasks(
                    active_tasks=active_tasks,
                    model_name=model_name,
                    temperature=temperature,
                    tool_choice=tool_choice,
                    max_wait_times=max_wait_times,
                    **kwargs
                )

                # 检查任务状态
                for task in active_tasks:
                    if self._should_stop_task(task):
                        if task.current_epoch >= self.max_epochs:
                            task.state = TaskState.TIMEOUT
                        else:
                            task.state = TaskState.COMPLETED

                await asyncio.sleep(0.1)  # 避免CPU占用过高

            except Exception as e:
                self.log_error(f"处理任务时发生错误: {e}")
                for task in active_tasks:
                    task.state = TaskState.ERROR
                break

        if loop_count >= max_loops:
            self.log_warning(f"达到最大循环次数 {max_loops}，强制终止")

        # 收集结果
        results = []
        for task in tasks:
            last_message = task.get_last_assistant_message()
            if last_message:
                results.append(last_message.content or "")
            else:
                results.append("")

        # 记录统计信息
        self._log_statistics()

        return results

    async def _process_tasks(
            self,
            active_tasks: List[Task],
            model_name: str,
            temperature: float,
            tool_choice: str,
            max_wait_times: int,
            **kwargs
    ) -> None:
        """处理任务"""

        if len(active_tasks) == 1:
            # 单任务处理
            await self._process_single_task(
                active_tasks[0], model_name, temperature, tool_choice, **kwargs
            )
        else:
            # 多任务并行处理
            await self._process_multiple_tasks(
                active_tasks, model_name, temperature, tool_choice, max_wait_times, **kwargs
            )

    async def _process_single_task(
            self,
            task: Task,
            model_name: str,
            temperature: float,
            tool_choice: str,
            **kwargs
    ) -> None:
        """处理单个任务"""

        self.log_info(f"任务 {task.task_id} 开始第 {task.current_epoch + 1} 轮处理")

        try:
            task.state = TaskState.PROCESSING

            payload = {
                "messages": task.get_messages_dict(),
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
            tasks: List[Task],
            model_name: str,
            temperature: float,
            tool_choice: str,
            max_wait_times: int,
            **kwargs
    ) -> None:
        """并行处理多个任务"""

        self.log_info(f"开始并行处理 {len(tasks)} 个任务")

        try:
            # 更新任务状态
            for task in tasks:
                task.state = TaskState.PROCESSING

            messages_list = [task.get_messages_dict() for task in tasks]

            payload = {
                "messages_list": messages_list,
                "model_name": model_name,
                "temperature": temperature,
                "max_concurrency": self.max_concurrency,
                **kwargs
            }

            if self.tool_manager.tools:
                payload["tools"] = self.tool_manager.tools
                payload["tool_choice"] = tool_choice

            responses = await llm_chat_parallel(**payload)

            if len(responses) != len(tasks):
                self.log_warning(
                    f"响应数量与任务数量不匹配: tasks={len(tasks)}, responses={len(responses)}"
                )

            async def handle_task(task: Task, response: OpenAIObject) -> None:
                try:
                    await self._handle_response(task, response)
                    self._stats["successful_requests"] += 1
                except Exception as error:
                    self.log_error(f"处理任务 {task.task_id} 的响应时发生错误: {error}")
                    task.state = TaskState.ERROR
                    self._stats["failed_requests"] += 1
                finally:
                    task.current_epoch += 1

            await asyncio.gather(
                *(handle_task(task, response) for task, response in zip(tasks, responses))
            )

            if len(tasks) > len(responses):
                for task in tasks[len(responses):]:
                    self.log_error(f"任务 {task.task_id} 未收到响应，标记为错误状态")
                    task.state = TaskState.ERROR
                    task.current_epoch += 1
                    self._stats["failed_requests"] += 1
            elif len(responses) > len(tasks):
                self.log_warning("收到多余的响应，已忽略")

        except Exception as e:
            self.log_error(f"并行处理任务时发生错误: {e}")
            for task in tasks:
                task.state = TaskState.ERROR
                task.current_epoch += 1
                self._stats["failed_requests"] += 1

        finally:
            self._stats["total_requests"] += len(tasks)

    async def _handle_response(self, task: Task, response: OpenAIObject) -> None:
        """处理LLM响应"""

        if not response or not hasattr(response, 'choices') or not response.choices:
            raise ValueError("无效的响应格式")

        choice = response.choices[0]
        message = choice.message

        processed_tool_calls = None
        if hasattr(message, 'tool_calls') and message.tool_calls:
            # 如果存在，将每个tool_call对象转换为字典
            processed_tool_calls = [tc.model_dump() for tc in message.tool_calls]

        # 创建助手消息
        assistant_message = Message(
            role=MessageRole.ASSISTANT,
            content=message.content or "",
            tool_calls=processed_tool_calls
        )

        task.add_message(assistant_message)

        # 处理工具调用
        if hasattr(message, 'tool_calls') and message.tool_calls:
            task.state = TaskState.WAITING_TOOL
            await self._handle_tool_calls(task, message.tool_calls)
        else:
            # 判断是否完成
            finish_reason = getattr(choice, 'finish_reason', 'stop')
            if finish_reason == 'stop':
                task.state = TaskState.COMPLETED
            else:
                task.state = TaskState.PROCESSING

        # 记录token使用
        if hasattr(response, 'usage') and response.usage:
            if hasattr(response.usage, 'total_tokens'):
                self.total_tokens += response.usage.total_tokens

    async def _handle_tool_calls(self, task: Task, tool_calls: List[Any]) -> None:
        """处理工具调用"""

        self.log_debug(f"任务 {task.task_id} 开始处理 {len(tool_calls)} 个工具调用")

        if not tool_calls:
            task.state = TaskState.PROCESSING
            return

        semaphore = asyncio.BoundedSemaphore(max(1, self.max_concurrency))

        async def process_tool_call(tool_call) -> Tuple[Message, bool]:
            if not hasattr(tool_call, 'function') or not hasattr(tool_call, 'id'):
                warning_msg = f"无效的工具调用格式: {tool_call}"
                self.log_warning(warning_msg)
                return Message(
                    role=MessageRole.TOOL,
                    content=warning_msg,
                    tool_call_id=getattr(tool_call, 'id', 'unknown'),
                    name=getattr(getattr(tool_call, 'function', None), 'name', 'unknown')
                ), False

            tool_name = tool_call.function.name
            tool_call_id = tool_call.id

            try:
                tool_args = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError as error:
                error_msg = f"工具参数JSON解析失败: {error}"
                self.log_error(error_msg)
                return Message(
                    role=MessageRole.TOOL,
                    content=error_msg,
                    tool_call_id=tool_call_id,
                    name=tool_name
                ), False

            async with semaphore:
                try:
                    self.log_info(f"任务 {task.task_id} 调用工具: {tool_name}")
                    tool_result = await self.tool_manager.call_tool_async(tool_name, **tool_args)
                    return Message(
                        role=MessageRole.TOOL,
                        content=str(tool_result),
                        tool_call_id=tool_call_id,
                        name=tool_name
                    ), True
                except Exception as error:
                    error_msg = f"调用工具时发生错误: {error}"
                    self.log_error(error_msg)
                    return Message(
                        role=MessageRole.TOOL,
                        content=error_msg,
                        tool_call_id=tool_call_id,
                        name=tool_name
                    ), False

        results = await asyncio.gather(*(process_tool_call(tool_call) for tool_call in tool_calls))

        for message, succeed in results:
            task.add_message(message)
            if succeed:
                self._stats["total_tool_calls"] += 1

        # 工具调用完成后，设置状态为处理中，等待下一轮LLM调用
        task.state = TaskState.PROCESSING

    def _should_stop_task(self, task: Task) -> bool:
        """判断任务是否应该停止"""
        return (
                task.state in [TaskState.COMPLETED, TaskState.ERROR] or
                task.current_epoch >= self.max_epochs
        )

    def _log_statistics(self) -> None:
        """记录统计信息"""
        duration = time.time() - self._stats["start_time"]

        self.log_info(f"""
Agent执行统计:
- 总耗时: {duration:.2f}秒
- 总请求数: {self._stats['total_requests']}
- 成功请求数: {self._stats['successful_requests']}
- 失败请求数: {self._stats['failed_requests']}
- 工具调用次数: {self._stats['total_tool_calls']}
- 总Token消耗: {self.total_tokens}
- 成功率: {self._stats['successful_requests'] / max(self._stats['total_requests'], 1) * 100:.1f}%
        """)

    def get_task_results(self) -> List[Dict[str, Any]]:
        """获取所有任务的结果"""
        results = []
        for task in self.task_manager.get_all_tasks():
            last_message = task.get_last_assistant_message()
            results.append({
                "task_id": task.task_id,
                "state": task.state.value,
                "current_epoch": task.current_epoch,
                "message_count": len(task.messages),
                "result": last_message.content if last_message else "",
                "created_at": task.created_at
            })
        return results

    def reset(self) -> None:
        """重置Agent状态"""
        self.task_manager.clear_completed_tasks()
        self.total_tokens = 0
        self._stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_tool_calls": 0,
            "start_time": time.time()
        }
        self.log_info("Agent状态已重置")


if __name__ == "__main__":
    TestAgent = BaseAgent()
    print("BaseAgent类已成功加载")
    # 测试并行回答
    async def test_parallel():
        user_inputs = [
            "帮我写一个Python函数，计算两个数的和。",
            "帮我写一个Python函数，计算一个列表的平均值。",
            "帮我写一个Python函数，判断一个字符串是否是回文。"
        ]
        results = await TestAgent.run_loop(
            model_name="glm-4.5",
            user_inputs=user_inputs,
            system_prompt="你是一个乐于助人的编程助手。",
            temperature=0.01,
            max_epochs=3
        )
        for idx, res in enumerate(results):
            print(f"任务 {idx + 1} 的回答:\n{res}\n")
    asyncio.run(test_parallel())