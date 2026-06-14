"""
Guardian API 爬虫
=================
利用 Guardian Open Platform 的免费 API 采集 BRI 相关文章。
注册：https://open-platform.theguardian.com/access/

使用：
    from guardian_scraper import scrape_guardian
    articles = scrape_guardian()   # 返回 list[dict]
"""

import json
import time
from datetime import datetime

import requests

from config import GUARDIAN_API_KEY, GUARDIAN_QUERY, GUARDIAN_FROM_DATE, \
    GUARDIAN_TO_DATE, GUARDIAN_PAGE_SIZE, FILES
from utils import polite_delay, make_article, append_jsonl, read_jsonl


API_BASE = "https://content.guardianapis.com/search"


def fetch_page(page: int) -> dict:
    """获取单页 Guardian API 搜索结果。"""
    params = {
        "q": GUARDIAN_QUERY,
        "from-date": GUARDIAN_FROM_DATE,
        "to-date": GUARDIAN_TO_DATE,
        "page-size": GUARDIAN_PAGE_SIZE,
        "page": page,
        "order-by": "newest",
        "show-fields": "body,headline,publication",
        "show-tags": "contributor",
        "api-key": GUARDIAN_API_KEY,
    }
    resp = requests.get(API_BASE, params=params, timeout=20)
    resp.raise_for_status()
    return resp.json()


def scrape_guardian(resume: bool = True) -> list[dict]:
    """
    采集 Guardian 上所有 BRI 相关文章。

    参数
    -----
    resume : bool
        如果 True 且已有部分结果，则从中断的页面继续，而非从零开始。

    返回
    -----
    list[dict]  标准格式的文章列表，同时也保存到 corpus_output/guardian.jsonl
    """
    if GUARDIAN_API_KEY == "YOUR_GUARDIAN_API_KEY_HERE":
        print("=" * 60)
        print("  请先在 config.py 中填入 GUARDIAN_API_KEY")
        print("  注册：https://open-platform.theguardian.com/access/")
        print("=" * 60)
        return []

    # 检查已有数据
    existing = read_jsonl(FILES["guardian"])
    existing_ids = {a["id"] for a in existing}
    print(f"  已有 {len(existing)} 篇 Guardian 文章")

    # 获取第一页，确认总页数
    print("  获取第一页以确认总数据量 …")
    data = fetch_page(1)
    total_pages = data["response"]["pages"]
    total_results = data["response"]["total"]
    print(f"  共 {total_results} 条结果，{total_pages} 页")

    articles = list(existing) if resume else []

    # 估算已采集的页码范围（Guardian 按 newest 排序）
    # 跳过那些我们已经完整采集的页面
    skip_pages = (len(existing) // GUARDIAN_PAGE_SIZE) if resume else 0

    for page in range(1, total_pages + 1):
        if page <= skip_pages:
            continue  # 已采集过的页面

        print(f"  采集第 {page}/{total_pages} 页 …")
        try:
            data = fetch_page(page)
        except Exception as e:
            print(f"  [第 {page} 页失败] {e}")
            continue

        for result in data["response"]["results"]:
            fields = result.get("fields") or {}
            url = result.get("webUrl", "")
            if url in existing_ids:
                continue

            article = make_article(
                source="The Guardian",
                url=url,
                date=result.get("webPublicationDate", "").split("T")[0],
                title=fields.get("headline", ""),
                text=fields.get("body", ""),
                lang="en",
                category="western",
            )
            if article and article["id"] not in existing_ids:
                append_jsonl(FILES["guardian"], article)
                articles.append(article)
                existing_ids.add(article["id"])

        # API 限速：Guardian 免费 tier 每天 500 次请求
        polite_delay()

    print(f"  ✅ Guardian 采集完成：共 {len(articles)} 篇")
    return articles


if __name__ == "__main__":
    scrape_guardian(resume=True)
