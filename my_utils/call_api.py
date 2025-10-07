import asyncio

import requests
import aiohttp
import os
import json
BASE_URL = "http://180.184.65.98:38880/atomgit/"

# 根据文本查询搜索论文片段
def search_papers(query, top_k=30):
    url = f"{BASE_URL}search_papers"
    params = {"query": query, "top_k": top_k}
    response = requests.get(url, params=params)
    return response.json()

async def async_query_by_paper_id(paper_id, top_k=100):
    url = f"{BASE_URL}query_by_paper_id"
    params = {"paper_id": paper_id, "top_k": top_k}
    async with aiohttp.ClientSession() as session:
        async with session.get(url, params=params) as response:
            return await response.json()

async def get_paper_database_name(paper_id_list, top_k=100):
    ''' 根据论文id列表并行请求论文内容 '''
    # paper_id_list的格式为：["paper_id1", "paper_id2", ...]
    tasks = [async_query_by_paper_id(ref_id, top_k=top_k) for ref_id in paper_id_list]
    results = await asyncio.gather(*tasks)

    processed_data = []

    for chunks in results:
        # 处理空结果的情况 - 使用上一个有效结果填充
        if not chunks:
            if processed_data:  # 确保列表非空
                processed_data.append(processed_data[-1])
            continue

        # 提取论文标题和来源数据库信息
        paper_info = {
            "paper_title": chunks[0].get('paper_title', ''),
            "paper_database": chunks[0].get('original_filename', '')
        }
        processed_data.append(paper_info)

    return processed_data


def set_llm_api_token(model_list, api_token):
    """ 为配置字典中指定的模型设置API token。 """
    from model_config.llm_api_config import CONFIG
    if api_token:
        for model_name in model_list:
            if model_name in CONFIG["MODELS"]:
                CONFIG["MODELS"][model_name]["token"] = api_token


if __name__ == "__main__":
    pass
    