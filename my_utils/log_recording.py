import csv
import json
import pandas as pd
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Optional, Dict, Any, List

class LoggingConfig:
    """日志配置类"""
    def __init__(
        self,
        log_dir: Optional[str] = None,
        log_level: int = logging.INFO,
        max_file_size: int = 10 * 1024 * 1024,  # 10MB
        backup_count: int = 5,
        console_output: bool = True,
        file_output: bool = True,
        log_format: Optional[str] = None
    ):
        self.log_dir = Path(log_dir) if log_dir else Path(__file__).parent.parent / "logs"
        self.log_level = log_level
        self.max_file_size = max_file_size
        self.backup_count = backup_count
        self.console_output = console_output
        self.file_output = file_output
        self.log_format = log_format or '[%(asctime)s] %(name)s %(levelname)s: %(message)s'


class Logging:
    """提供日志功能"""

    def __init__(self, config: Optional[LoggingConfig] = None, logger_name: Optional[str] = None):
        self.config = config or LoggingConfig()
        self.logger = logging.getLogger(logger_name or self.__class__.__name__)
        self._setup_logger()

    def _setup_logger(self):
        """设置日志记录器"""
        try:
            # 创建日志目录
            self.config.log_dir.mkdir(parents=True, exist_ok=True)

            # 清除现有处理器
            for handler in self.logger.handlers[:]:
                self.logger.removeHandler(handler)

            # 设置日志级别
            self.logger.setLevel(self.config.log_level)

            # 创建格式化器
            formatter = logging.Formatter(self.config.log_format)

            # 控制台处理器
            if self.config.console_output:
                console_handler = logging.StreamHandler()
                console_handler.setFormatter(formatter)
                self.logger.addHandler(console_handler)

            # 文件处理器（带轮转）
            if self.config.file_output:
                log_file = self.config.log_dir / "project_operation.log"
                file_handler = RotatingFileHandler(
                    log_file,
                    maxBytes=self.config.max_file_size,
                    backupCount=self.config.backup_count,
                    encoding='utf-8'
                )
                file_handler.setFormatter(formatter)
                self.logger.addHandler(file_handler)

        except Exception as e:
            # 如果设置失败，至少保证基本功能可用
            fallback_handler = logging.StreamHandler()
            fallback_handler.setFormatter(logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s'))
            self.logger.addHandler(fallback_handler)
            self.logger.setLevel(logging.INFO)
            self.log_error(f"日志设置失败，使用基本配置: {e}")

    def log_info(self, message: str):
        self.logger.info(message)

    def log_warning(self, message: str):
        self.logger.warning(message)

    def log_error(self, message: str):
        self.logger.error(message)

    def log_debug(self, message: str):
        self.logger.debug(message)

# 记录对话到CSV文件
def log_conversation_to_csv(question, response, filename='../logs/questions_answers.csv'):
    # 确保目录存在
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    # 遍历response列表
    if not response or not hasattr(response, 'choices') or not response.choices:
        return
    for choice in response.choices:
        if not hasattr(choice, 'message'):
            continue
        answer = ''
        if hasattr(choice.message, 'content'):
            answer = choice.message.content

        # choice.message.tool_calls列表，获取function对象的arguments和name值
        if hasattr(choice.message, 'tool_calls') and choice.message.tool_calls:
            for tool_call in choice.message.tool_calls:
                answer += f"{tool_call.function.name}：{tool_call.function.arguments}\n"

        if not hasattr(choice, 'index'):
            choice.index = -1

        # 创建新的数据行
        new_row = pd.DataFrame({
            'question': [question],
            'answer': [answer],
            'finish_reason': [choice.finish_reason],
            'index': [choice.index],
            'timestamp': [time.time()],
            'response_time': [datetime.fromtimestamp(time.time()).strftime('%Y-%m-%d %H:%M:%S')]
        })

        # 如果文件存在，追加数据；否则创建新文件
        if os.path.exists(filename):
            new_row.to_csv(filename, mode='a', header=False, index=False, encoding='utf-8-sig')
        else:
            new_row.to_csv(filename, index=False, encoding='utf-8-sig')