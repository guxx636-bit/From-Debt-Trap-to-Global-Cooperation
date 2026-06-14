"""
NYT (New York Times) 爬虫
========================
通过 NYT Article Search API 采集 BRI 相关文章。

注册：https://developer.nytimes.com/
免费 tier：每分钟 5 次请求，每天 500 次 → 足够采 1000+ 篇。

使用：
    from nyt_scraper import scrape_nyt
    articles = scrape_nyt()
"""

import json
import time
from datetime import datetime

import requests

from config import (
    NYT_API_KEY, NYT_QUERY, NYT_FROM_DATE, NYT_TO_DATE, FILES,
)
from utils import make_article, append_jsonl, read_jsonl


API_BASE = "https://api.nytimes.com/svc/search/v2/articlesearch.json"


def fetch_page(page: int) -> dict:
    """获取单页 NYT API 搜索结果（每页 10 条）。"""
    params = {
        "q": NYT_QUERY,
        "begin_date": NYT_FROM_DATE.replace("-", ""),
        "end_date": NYT_TO_DATE.replace("-", ""),
        "page": page,
        "sort": "newest",
        "api-key": NYT_API_KEY,
    }
    resp = requests.get(API_BASE, params=params, timeout=20)
    resp.raise_for_status()
    return resp.json()


def scrape_nyt(resume: bool = True) -> list[dict]:
    """
    采集 NYT 上所有 BRI 相关文章。

    NYT API 限制：
    - 每页 10 条，最多返回 100 页（1000 条）
    - 免费 tier 每分钟 5 次请求
    - 因此务必使用 resume=True 从中断处继续

    参数
    -----
    resume : bool  如果 True 且已有部分结果，则从中断继续

    返回
    -----
    list[dict]
    """
    if not NYT_API_KEY:
        print("=" * 60)
        print("  请先在 config.py 中填入 NYT_API_KEY")
        print("  注册：https://developer.nytimes.com/")
        print("=" * 60)
        return []

    # 检查已有数据
    existing = read_jsonl(FILES["nyt"])
    existing_ids = {a["id"] for a in existing}
    print(f"  已有 {len(existing)} 篇 NYT 文章")

    # 获取第一页，确认总数据量
    print("  获取第一页以确认总数据量 …")
    try:
        data = fetch_page(0)
    except Exception as e:
        print(f"  ❌ 第一页请求失败: {e}")
        print("    检查你的 API Key 是否正确")
        return []

    # 调试：打印 API 返回结构
    if "response" not in data:
        print(f"  ❌ API 返回异常: {json.dumps(data, ensure_ascii=False)[:800]}")
        return []

    resp = data["response"]
    print(f"  response 字段: {list(resp.keys())}")
    print(f"  docs 数量: {len(resp.get('docs', []))}")

    # 获取总结果数
    total_hits = resp.get("metadata", {}).get("hits", 0)
    if total_hits == 0:
        total_hits = resp.get("meta", {}).get("hits", 0)
    if total_hits == 0:
        # fallback
        print("  ⚠️ 未找到总结果数，预留 100 页上限")
        total_hits = 1000

    total_pages = min(99, max(1, total_hits // 10 + 1))
    print(f"  共 {total_hits} 条结果，{total_pages} 页（API 上限 100 页）")

    articles = list(existing) if resume else []
    skip_pages = (len(existing) // 10) if resume else 0

    for page in range(total_pages):
        if page < skip_pages:
            continue

        print(f"  采集第 {page + 1}/{total_pages} 页 …")

        try:
            data = fetch_page(page)
        except Exception as e:
            print(f"  [第 {page} 页失败] {e}")
            # NYT 免费 tier 500 次/天，可能超限
            if "429" in str(e) or "Too Many Requests" in str(e):
                print("  ⚠️ 可能达到 API 速率限制，等待 60 秒后重试 …")
                time.sleep(60)
                try:
                    data = fetch_page(page)
                except Exception as e2:
                    print(f"  [重试仍然失败] {e2}")
                    continue
            else:
                continue

        for doc in data["response"]["docs"]:
            url = doc.get("web_url", "")
            doc_id = doc.get("_id", "")
            if doc_id in existing_ids:
                continue

            headline = (doc.get("headline") or {}).get("main", "")
            snippet = doc.get("snippet") or ""
            lead = doc.get("lead_paragraph") or ""
            abstract = doc.get("abstract") or ""

            # NYT API 正文较短，组合多个字段达到 200 字下限
            full_text = f"{lead}\n{snippet}\n{abstract}" if lead else f"{snippet}\n{abstract}"

            # 提取日期
            pub_date = None
            if doc.get("pub_date"):
                pub_date = doc["pub_date"].split("T")[0]
            elif doc.get("publication_date"):
                pub_date = doc["publication_date"].split("T")[0]

            article = make_article(
                source="New York Times",
                url=url,
                date=pub_date,
                title=headline,
                text=full_text,
                lang="en",
                category="western",
            )
            if article and article["id"] not in existing_ids:
                append_jsonl(FILES["nyt"], article)
                articles.append(article)
                existing_ids.add(article["id"])

        # NYT 免费 tier 每分钟 5 次 → 每次请求后等 1 秒就够了
        # 但为了保险，每页等 1.5 秒
        time.sleep(1.5)

    print(f"  ✅ NYT 采集完成：共 {len(articles)} 篇（本次新增 {len(articles) - len(existing)}）")
    return articles


if __name__ == "__main__":
    scrape_nyt(resume=True)
