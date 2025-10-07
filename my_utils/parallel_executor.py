import concurrent.futures
import asyncio
import inspect
import time
from typing import List, Dict, Any, Callable, Tuple, Optional, Union, TypeVar


def run_async_in_thread(async_func: Callable, *args, **kwargs) -> Any:
    """在当前线程中创建一个新的事件循环并运行异步函数"""
    return asyncio.run(async_func(*args, **kwargs))


def parallel_execute(
        functions_with_args: List[Tuple[Callable, List[Any], Dict[str, Any]]],
        max_workers: Optional[int] = None
    ) -> List[Any]:
    """
    并行执行任意多个函数（支持同步和异步函数）

    参数:
        functions_with_args: 函数及其参数的列表，每个元素是一个三元组(function, args, kwargs)
            - function: 要执行的函数（可以是同步或异步）
            - args: 位置参数列表
            - kwargs: 关键字参数字典
        max_workers: 最大工作线程数

    返回:
        包含所有函数执行结果的列表，顺序与输入函数列表相同
    """
    results = [None] * len(functions_with_args)  # 预分配结果列表

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 创建未来任务和对应索引的映射
        future_to_index = {}

        # 提交所有任务
        for i, (func, args, kwargs) in enumerate(functions_with_args):
            # 判断是否是异步函数
            if inspect.iscoroutinefunction(func):
                # 如果是异步函数，提交一个包装器来运行它
                future = executor.submit(run_async_in_thread, func, *args, **kwargs)
            else:
                # 如果是同步函数，直接提交
                future = executor.submit(func, *args, **kwargs)

            future_to_index[future] = i

        # 收集结果并按原始索引更新结果列表
        for future in concurrent.futures.as_completed(future_to_index):
            index = future_to_index[future]
            try:
                results[index] = future.result()
            except Exception as e:
                # 保存异常信息而不是结果
                results[index] = e

    return results


def parallel_execute_dict(
        functions_dict: Dict[str, Tuple[Callable, List[Any], Dict[str, Any]]],
        max_workers: Optional[int] = None
    ) -> Dict[str, Any]:
    """
    并行执行任意多个函数并以字典形式返回结果（支持同步和异步函数）

    参数:
        functions_dict: 函数及其参数的字典，键为函数名或标识符，值为三元组(function, args, kwargs)
            - function: 要执行的函数（可以是同步或异步）
            - args: 位置参数列表
            - kwargs: 关键字参数字典
        max_workers: 最大工作线程数

    返回:
        包含所有函数执行结果的字典，键与输入字典相同
    """
    keys = list(functions_dict.keys())
    functions_with_args = [functions_dict[key] for key in keys]

    results = parallel_execute(functions_with_args, max_workers)

    return {key: result for key, result in zip(keys, results)}


# 提供一个更简单的接口，适合常见的并行执行场景
def run_parallel(
        *functions_with_args: Union[Callable, Tuple[Callable, List[Any], Dict[str, Any]]],
        max_workers: Optional[int] = None
    ) -> List[Any]:
    """
    以简化的方式并行执行多个函数

    用法:
    1. 不带参数的函数: run_parallel(func1, func2, func3)
    2. 带参数的函数: run_parallel((func1, [arg1, arg2], {}), (func2, [], {"key": value}))
    3. 混合方式: run_parallel(func1, (func2, [arg1], {}))

    参数:
        *functions_with_args: 可变参数，接受函数或者(函数, 参数列表, 关键字参数字典)的元组
        max_workers: 最大工作线程数

    返回:
        包含所有函数执行结果的列表，顺序与输入函数相同
    """
    processed_functions = []

    for item in functions_with_args:
        if callable(item):
            # 如果是直接传入的函数，无参数
            processed_functions.append((item, [], {}))
        elif isinstance(item, tuple) and len(item) >= 1 and callable(item[0]):
            # 如果是(函数, 参数)形式的元组
            func = item[0]
            args = item[1] if len(item) > 1 and isinstance(item[1], list) else []
            kwargs = item[2] if len(item) > 2 and isinstance(item[2], dict) else {}
            processed_functions.append((func, args, kwargs))
        else:
            raise ValueError(f"无效的函数参数: {item}")

    return parallel_execute(processed_functions, max_workers)





def demo_parallel_executor():
    # 同步函数示例
    def slow_calculation(x, y, sleep_time=3):
        """模拟耗时计算"""
        time.sleep(sleep_time)
        return x * y

    # 异步函数示例
    async def async_fetch(url, timeout=2):
        """模拟异步网络请求"""
        await asyncio.sleep(timeout)  # 模拟网络延迟
        return f"Data from {url}"

    # 不带参数的函数
    def func1():
        time.sleep(3)
        return "函数1完成"

    # # 并行执行多个函数
    # results = run_parallel(
    #     (slow_calculation, [5, 6], {"sleep_time": 2}),
    #     (slow_calculation, [10, 10], {}),
    #     (func1, [], {}),
    #     (async_fetch, ["https://example.com"], {"timeout": 4.5})
    # )

    start = time.time()

    # 使用字典形式执行和命名结果
    functions_dict = {
        "计算1": (slow_calculation, [7, 8], {"sleep_time": 5}),
        "计算2": (slow_calculation, [3, 4], {"sleep_time": 1}),
        "函数1": (func1, [], {}),
        "网络请求": (async_fetch, ["https://api.example.com"], {})
    }
    results_dict = parallel_execute_dict(functions_dict)

    end = time.time()

    print(f"命名结果:")
    for name, result in results_dict.items():
        print(f"  {name}: {result}")
    print(f"耗时: {end - start:.2f}秒 (预期大约5秒)\n")


if __name__ == "__main__":
    demo_parallel_executor()