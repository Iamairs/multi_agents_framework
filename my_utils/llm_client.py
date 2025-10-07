import json
import time
import asyncio
from typing import Optional, Dict, Any, List, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

try:
    from openai import OpenAI, AsyncOpenAI
except ImportError:
    OpenAI = AsyncOpenAI = None

try:
    import google.generativeai as genai
    from google.generativeai.types import GenerationConfig
except ImportError:
    genai = None

from model_config.llm_api_config import CONFIG
from my_utils.log_recording import Logging, log_conversation_to_csv


class APIType(Enum):
    """支持的API类型"""
    OPENAI = "openai"
    OPENAI_COMPATIBLE = "openai_compatible"
    GEMINI = "gemini"
    CUSTOM = "custom"


@dataclass
class ModelConfig:
    """模型配置"""
    name: str
    api_type: APIType
    api_key: str
    model_id: str
    base_url: Optional[str] = None
    max_tokens: Optional[int] = None
    timeout: int = 30


class OpenAIObject:
    """模拟OpenAI SDK的对象属性访问"""

    def __init__(self, data: Dict):
        # 自动转换字典值为对象
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, OpenAIObject(value))
            elif isinstance(value, list):
                setattr(self, key, [OpenAIObject(v) if isinstance(v, dict) else v for v in value])
            else:
                setattr(self, key, value)

    def model_dump(self) -> Dict:
        """将 OpenAIObject 对象递归地转换为字典"""
        data = {}
        for key, value in self.__dict__.items():
            if isinstance(value, OpenAIObject):
                data[key] = value.model_dump()
            elif isinstance(value, list):
                data[key] = [v.model_dump() if isinstance(v, OpenAIObject) else v for v in value]
            else:
                data[key] = value
        return data

    def __repr__(self):
        return f"<OpenAIObject {self.__dict__}>"


def retry_on_error(max_retries=3, initial_wait=1, wait_increment=1):
    """装饰器，用于在发生异常时自动重试函数，并递增等待时间"""

    def decorator(func):
        async def async_wrapper(*args, **kwargs):
            retries = 0
            wait_time = initial_wait
            while retries < max_retries:
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    retries += 1
                    print(f"发生错误: {e}，正在重试 ({retries}/{max_retries})，等待 {wait_time} 秒")
                    await asyncio.sleep(wait_time)
                    wait_time += wait_increment
            print(f"达到最大重试次数 ({max_retries})，放弃")
            return None

        def sync_wrapper(*args, **kwargs):
            retries = 0
            wait_time = initial_wait
            while retries < max_retries:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    retries += 1
                    print(f"发生错误: {e}，正在重试 ({retries}/{max_retries})，等待 {wait_time} 秒")
                    time.sleep(wait_time)
                    wait_time += wait_increment
            print(f"达到最大重试次数 ({max_retries})，放弃")
            return None

        # 检查函数是否为协程函数
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator


class UniversalLLMClient(Logging):
    """通用LLM客户端，支持OpenAI、Gemini和第三方API"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self._openai_client = None
        self._async_openai_client = None
        self._gemini_model = None
        self._http_client = None
        self._async_http_client = None

        self._initialize_clients()

    def _initialize_clients(self):
        """初始化各种客户端"""
        try:
            if self.config.api_type in [APIType.OPENAI, APIType.OPENAI_COMPATIBLE]:
                if OpenAI is None:
                    raise ImportError("OpenAI library not installed. pip install openai")

                kwargs = {"api_key": self.config.api_key}
                if self.config.base_url:
                    kwargs["base_url"] = self.config.base_url

                self._openai_client = OpenAI(**kwargs)
                self._async_openai_client = AsyncOpenAI(**kwargs)

            elif self.config.api_type == APIType.GEMINI:
                if genai is None:
                    raise ImportError("Google Generative AI library not installed. pip install google-generativeai")

                genai.configure(api_key=self.config.api_key)
                self._gemini_model = genai.GenerativeModel(self.config.model_id or self.config.name)

            elif self.config.api_type == APIType.CUSTOM:
                self._http_client = httpx.Client(timeout=self.config.timeout)
                self._async_http_client = httpx.AsyncClient(timeout=self.config.timeout)

        except Exception as e:
            self.log_error(f"初始化客户端失败: {str(e)}")
            raise

    def _convert_messages_for_gemini(self, messages: List[Dict]) -> List[Dict]:
        """转换消息格式为Gemini兼容格式"""
        gemini_messages = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")

            if role == "system":
                # Gemini没有system角色，将其转换为user消息
                gemini_messages.append({"role": "user", "parts": [content]})
            elif role == "user":
                gemini_messages.append({"role": "user", "parts": [content]})
            elif role == "assistant":
                gemini_messages.append({"role": "model", "parts": [content]})

        return gemini_messages

    def _convert_gemini_response(self, response) -> Dict:
        """转换Gemini响应为OpenAI格式"""
        try:
            content = response.text if hasattr(response, 'text') else ""

            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": content,
                            "tool_calls": None
                        },
                        "finish_reason": "stop"
                    }
                ],
                "usage": {
                    "prompt_tokens": getattr(response.usage_metadata, 'prompt_token_count', 0) if hasattr(response,
                                                                                                          'usage_metadata') else 0,
                    "completion_tokens": getattr(response.usage_metadata, 'candidates_token_count', 0) if hasattr(
                        response, 'usage_metadata') else 0,
                    "total_tokens": getattr(response.usage_metadata, 'total_token_count', 0) if hasattr(response,
                                                                                                        'usage_metadata') else 0
                }
            }
        except Exception as e:
            self.log_error(f"转换Gemini响应失败: {str(e)}")
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"Error processing response: {str(e)}",
                            "tool_calls": None
                        },
                        "finish_reason": "error"
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            }

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.RequestError))
    )
    def _call_llm(self, payload: Dict) -> Union[Dict, OpenAIObject]:
        """同步调用LLM API"""
        try:
            if not payload or not payload.get('messages'):
                raise ValueError("传入的payload不正确")

            self.log_info(f"开始调用模型：{self.config.name}")
            call_start_time = time.time()

            if self.config.api_type in [APIType.OPENAI, APIType.OPENAI_COMPATIBLE]:
                response = self._call_openai_api(payload)
            elif self.config.api_type == APIType.GEMINI:
                response = self._call_gemini_api(payload)
            elif self.config.api_type == APIType.CUSTOM:
                response = self._call_custom_api(payload)
            else:
                raise ValueError(f"不支持的API类型: {self.config.api_type}")

            call_duration = time.time() - call_start_time
            self.log_info(f"{self.config.name}模型回复耗时: {call_duration:.2f}秒")

            return response

        except Exception as e:
            self.log_error(f"调用LLM时发生错误: {str(e)}")
            raise

    def _call_openai_api(self, payload: Dict) -> Any:
        """调用OpenAI兼容的API"""
        try:
            # 移除不需要的参数
            openai_payload = {k: v for k, v in payload.items() if k not in ['model']}
            openai_payload['model'] = self.config.model_id

            responses = self._openai_client.chat.completions.create(**openai_payload)

            thinking_response = ""
            answer_response = ""
            full_content = ""

            if payload.get('stream'):
                # 流式响应处理
                for chunk in responses:
                    if chunk.choices:
                        # 检查是否有内容或推理内容
                        if chunk.choices[0].delta.content:
                            delta = chunk.choices[0].delta.content
                            answer_response += delta
                        elif chunk.choices[0].delta.model_extra and chunk.choices[0].delta.model_extra.get("reasoning_content", ""):
                            delta = chunk.choices[0].delta.model_extra["reasoning_content"]
                            thinking_response += delta
                full_content = f"<think>{thinking_response}</think>\n{answer_response}"
                print(f"完整内容为：{full_content}")

                # 构造成非流式响应格式
                responses = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": full_content,
                                "tool_calls": None
                            },
                            "finish_reason": "stop",
                            "index": 0
                        }
                    ],
                    "usage": {}
                }

            return responses

        except Exception as e:
            self.log_error(f"调用OpenAI API失败: {str(e)}")
            raise

    def _call_gemini_api(self, payload: Dict) -> Dict:
        """调用Gemini API"""
        try:
            messages = self._convert_messages_for_gemini(payload.get('messages', []))

            # 构建聊天内容
            if len(messages) == 1:
                # 单轮对话
                content = messages[0]['parts'][0]
                response = self._gemini_model.generate_content(content)
            else:
                # 多轮对话
                chat = self._gemini_model.start_chat()
                for msg in messages[:-1]:
                    if msg['role'] == 'user':
                        chat.send_message(msg['parts'][0])

                # 发送最后一条消息
                response = chat.send_message(messages[-1]['parts'][0])

            return self._convert_gemini_response(response)

        except Exception as e:
            self.log_error(f"调用Gemini API失败: {str(e)}")
            raise

    def _call_custom_api(self, payload: Dict) -> Dict:
        """调用自定义API"""
        try:
            headers = {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json"
            }

            custom_payload = payload.copy()
            custom_payload['model'] = self.config.model_id

            response = self._http_client.post(
                self.config.base_url,
                json=custom_payload,
                headers=headers
            )
            response.raise_for_status()

            result = response.json()
            if not result.get('choices'):
                raise ValueError(f"API响应数据格式错误: {result}")

            return result

        except Exception as e:
            self.log_error(f"调用自定义API失败: {str(e)}")
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.RequestError))
    )
    async def _call_llm_async(self, payload: Dict) -> Union[Dict, OpenAIObject]:
        """异步调用LLM API"""
        try:
            if not payload or not payload.get('messages'):
                raise ValueError("传入的payload不正确")

            self.log_info(f"开始异步调用模型：{self.config.name}")
            call_start_time = time.time()

            if self.config.api_type in [APIType.OPENAI, APIType.OPENAI_COMPATIBLE]:
                response = await self._call_openai_api_async(payload)
            elif self.config.api_type == APIType.GEMINI:
                response = await self._call_gemini_api_async(payload)
            elif self.config.api_type == APIType.CUSTOM:
                response = await self._call_custom_api_async(payload)
            else:
                raise ValueError(f"不支持的API类型: {self.config.api_type}")

            call_duration = time.time() - call_start_time
            self.log_info(f"{self.config.name}模型异步回复耗时: {call_duration:.2f}秒")

            return response

        except Exception as e:
            self.log_error(f"异步调用LLM时发生错误: {str(e)}")
            raise

    async def _call_openai_api_async(self, payload: Dict) -> Any:
        """异步调用OpenAI兼容的API"""
        try:
            openai_payload = {k: v for k, v in payload.items() if k not in ['model']}
            openai_payload['model'] = self.config.model_id

            response = await self._async_openai_client.chat.completions.create(**openai_payload)

            thinking_response = ""
            answer_response = ""
            full_content = ""

            if payload.get('stream'):
                # 流式响应处理
                async for chunk in response:
                    if chunk.choices:
                        # 检查是否有内容或推理内容
                        if chunk.choices[0].delta.content:
                            delta = chunk.choices[0].delta.content
                            answer_response += delta
                        elif chunk.choices[0].delta.model_extra and chunk.choices[0].delta.model_extra.get("reasoning_content", ""):
                            delta = chunk.choices[0].delta.model_extra["reasoning_content"]
                            thinking_response += delta
                full_content = f"<think>\n{thinking_response}\n</think>\n{answer_response}"
                # 构造成非流式响应格式
                response = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": full_content,
                                "tool_calls": None
                            },
                            "finish_reason": "stop",
                            "index": 0
                        }
                    ]
                }

            return response

        except Exception as e:
            self.log_error(f"异步调用OpenAI API失败: {str(e)}")
            raise

    async def _call_gemini_api_async(self, payload: Dict) -> Dict:
        """异步调用Gemini API"""
        try:
            # Gemini的异步调用需要在线程池中执行
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(
                None,
                self._call_gemini_api,
                payload
            )
            return response

        except Exception as e:
            self.log_error(f"异步调用Gemini API失败: {str(e)}")
            raise

    async def _call_custom_api_async(self, payload: Dict) -> Dict:
        """异步调用自定义API"""
        try:
            headers = {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json"
            }

            custom_payload = payload.copy()
            custom_payload['model'] = self.config.model_id

            response = await self._async_http_client.post(
                self.config.base_url,
                json=custom_payload,
                headers=headers
            )
            response.raise_for_status()

            result = response.json()
            if not result.get('choices'):
                raise ValueError(f"API响应数据格式错误: {result}")

            return result

        except Exception as e:
            self.log_error(f"异步调用自定义API失败: {str(e)}")
            raise

    async def call_llm_parallel(self, payloads: List[Dict], max_concurrency: int = 20) -> List[Dict]:
        """并行调用LLM API"""
        if not payloads:
            return []

        try:
            self.log_info(f"开始并行调用{len(payloads)}个请求")
            start_time = time.time()

            # 使用有界信号量控制并发数，避免零或负值
            effective_concurrency = max(1, min(max_concurrency, len(payloads)))
            semaphore = asyncio.BoundedSemaphore(effective_concurrency)

            responses: List[Optional[Dict]] = [None] * len(payloads)

            async def execute(index: int, payload: Dict) -> None:
                async with semaphore:
                    try:
                        responses[index] = await self._call_llm_async(payload)
                    except Exception as error:
                        self.log_error(f"并行调用中的单个请求失败: {error}")
                        responses[index] = {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": f"Error: {error}",
                                        "tool_calls": None
                                    },
                                    "finish_reason": "error"
                                }
                            ],
                            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                        }

            # 并发执行所有请求，并保持响应顺序
            await asyncio.gather(
                *(execute(index, payload) for index, payload in enumerate(payloads))
            )

            duration = time.time() - start_time
            self.log_info(f"并行调用完成，总耗时: {duration:.2f}秒")

            return responses  # type: ignore[return-value]

        except Exception as e:
            self.log_error(f"并行调用框架错误: {str(e)}")
            raise

    def __del__(self):
        """清理资源"""
        try:
            if self._http_client:
                self._http_client.close()
            if self._async_http_client:
                asyncio.create_task(self._async_http_client.aclose())
        except Exception:
            # RuntimeWarning: coroutine 'AsyncClient.aclose' was never awaited
            pass


def create_model_config(model_name: str) -> ModelConfig:
    """从配置创建ModelConfig对象"""
    try:
        model_config = CONFIG["MODELS"][model_name]

        # 根据模型名称或配置推断API类型
        api_type = APIType.OPENAI_COMPATIBLE  # 默认值

        if model_config.get("calling_style", "").lower() == "openai":
            api_type = APIType.OPENAI
        elif model_config.get("calling_style", "").lower() == "google":
            api_type = APIType.GEMINI
        elif model_config.get("calling_style", "").lower() == "custom":
            api_type = APIType.CUSTOM
        else:
            raise ValueError(f"模型（{model_name}）未明确指定API类型，请检测配置文件")

        return ModelConfig(
            name=model_config.get("name", model_name),
            api_type=api_type,
            api_key=model_config.get("token"),
            base_url=model_config.get("api_url"),
            model_id=model_config.get("model_id"),
            max_tokens=model_config.get("max_tokens"),
            timeout=model_config.get("timeout", 30)
        )

    except KeyError as e:
        raise ValueError(f"模型配置不存在或缺少必要字段: {str(e)}")


def llm_chat(
        messages: List[Dict] = None,
        model_name: str = "gpt-4o",
        stream: bool = False,
        temperature: float = 0.5,
        tools: List = None,
        tool_choice: str = "auto",
        **kwargs
) -> OpenAIObject:
    """同步调用LLM"""
    logger = Logging()

    if messages is None:
        messages = []
    if tools is None:
        tools = []

    try:
        config = create_model_config(model_name)
        client = UniversalLLMClient(config)

        payload = {
            "messages": messages,
            "stream": stream,
            "temperature": temperature,
            **kwargs
        }

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        response = client._call_llm(payload)

        # 统一转换为OpenAIObject格式
        if isinstance(response, dict):
            response = OpenAIObject(response)

        # 记录对话
        log_conversation_to_csv(
            json.dumps(payload.get('messages'), ensure_ascii=False),
            response
        )

        logger.log_info(f"用户输入指令: \n{str(messages)}")

        # 记录响应信息
        if hasattr(response, 'choices') and response.choices:
            choice = response.choices[0]
            if hasattr(choice, 'message'):
                message = choice.message
                if hasattr(message, 'tool_calls') and message.tool_calls:
                    answer = ""
                    for tool_call in message.tool_calls:
                        if hasattr(tool_call, 'function'):
                            answer += f"[{tool_call.function.name}：{tool_call.function.arguments}]  "
                    logger.log_info(f"模型调用工具: \n{answer}")
                elif hasattr(message, 'content'):
                    logger.log_info(f"模型返回结果: \n{str(message.content)}")

        return response

    except Exception as e:
        logger.log_error(f"程序执行出错: {str(e)}")
        raise


async def llm_chat_parallel(
        messages_list: List[List[Dict]] = None,
        model_name: str = "gpt-4o",
        temperature: float = 0.5,
        tools: List = None,
        tool_choice: str = "auto",
        max_concurrency: int = 20,
        **kwargs
) -> List[OpenAIObject]:
    """异步并行调用LLM"""
    logger = Logging()

    if messages_list is None:
        messages_list = []
    if tools is None:
        tools = []

    try:
        config = create_model_config(model_name)
        client = UniversalLLMClient(config)

        payloads = []
        for messages in messages_list:
            payload = {
                "messages": messages,
                "temperature": temperature,
                **kwargs
            }

            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = tool_choice

            payloads.append(payload)

        responses = await client.call_llm_parallel(payloads, max_concurrency)

        # 转换为OpenAIObject格式并记录日志
        processed_responses = []
        for i, response in enumerate(responses):
            if isinstance(response, dict):
                response = OpenAIObject(response)

            processed_responses.append(response)

            # 记录对话
            log_conversation_to_csv(
                json.dumps(payloads[i].get('messages'), ensure_ascii=False),
                response if not isinstance(response, Exception) else {"error": str(response)}
            )

            # 记录日志
            logger.log_info(f"输入指令为: \n{str(messages_list[i])}")

            if hasattr(response, 'choices') and response.choices:
                choice = response.choices[0]
                if hasattr(choice, 'message'):
                    message = choice.message
                    finish_reason = getattr(choice, 'finish_reason', 'unknown')

                    if hasattr(message, 'tool_calls') and message.tool_calls:
                        answer = ""
                        for tool_call in message.tool_calls:
                            if hasattr(tool_call, 'function'):
                                answer += f"[{tool_call.function.name}：{tool_call.function.arguments}]  "
                        logger.log_info(f"模型调用工具: \n{answer}")
                    elif hasattr(message, 'content') and finish_reason == 'stop':
                        logger.log_info(f"模型返回结果: \n{str(message.content)}")
                    else:
                        logger.log_warning(f"模型返回非预期状态: finish_reason='{finish_reason}'")

        return processed_responses

    except Exception as e:
        logger.log_error(f"并行调用api时执行出错: {str(e)}")
        # 返回错误响应而不是抛出异常
        error_responses = []
        for i in range(len(messages_list) if messages_list else 1):
            error_response = OpenAIObject({
                "choices": [
                    {
                        "message": {
                            "content": f"Error in llm_chat_parallel: {str(e)}",
                            "role": "assistant"
                        },
                        "finish_reason": "error"
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            })
            error_responses.append(error_response)
        return error_responses


if __name__ == "__main__":
    res = llm_chat(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"}
        ],
        model_name="gemini-2.5-pro",
        stream=False,
        temperature=0.7,
    )
    print(res)