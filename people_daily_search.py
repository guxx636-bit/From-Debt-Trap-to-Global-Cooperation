#!/usr/bin/env python3
"""
人民网搜索 → 提取文章 URL → 导入 chinese_scraper
=================================================
直接从 search.people.cn 搜"一带一路"，把结果 URL 收集后
传给 chinese_scraper 提取正文。

用法：
    python3 people_daily_search.py
"""

import re
import sys
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

# 从 chinese_scraper 导入函数
from chinese_scraper import scrape_chinese


# ── 参数 ──
BASE_URL = "http://search.people.cn/s"
KEYWORD = "一带一路"
MAX_PAGES = 20     # 搜前 20 页

# 用户代理
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
}


def fetch_search_page(keyword: str, page: int = 1) -> str | None:
    """获取人民网搜索结果页的 HTML。"""
    params = {
        "keyword": keyword,
        "st": "0",          # 全部
        "page": str(page),
        "_": str(hash(str(page))),  # cache buster
    }
    try:
        resp = requests.get(BASE_URL, params=params, headers=HEADERS, timeout=15)
        if resp.status_code == 200:
            return resp.text
        else:
            print(f"  [HTTP {resp.status_code}] page {page}")
            return None
    except Exception as e:
        print(f"  [请求失败 page {page}] {e}")
        return None


def extract_urls(html: str) -> list[str]:
    """从人民网搜索结果 HTML 中提取文章 URL。"""
    soup = BeautifulSoup(html, "lxml")
    urls = set()

    # 尝试多种可能的选择器
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        # 人民网文章 URL 通常包含 people.com.cn
        if "people.com.cn" in href and len(href) > 40:
            if href.startswith("//"):
                href = "https:" + href
            elif href.startswith("/"):
                href = urljoin("http://people.com.cn", href)
            urls.add(href)

    # 也试试搜索结果中常见的 h3 > a 结构
    for a in soup.select("h3 a, h2 a, .result-title a, .title a"):
        href = a.get("href", "").strip()
        if href and "people.com.cn" in href:
            if href.startswith("//"):
                href = "https:" + href
            urls.add(href)

    return list(urls)


def main():
    print(f"{'='*60}")
    print(f"  人民网搜索: {KEYWORD}")
    print(f"{'='*60}")

    all_urls = set()

    for page in range(1, MAX_PAGES + 1):
        print(f"  搜索第 {page}/{MAX_PAGES} 页 …")
        html = fetch_search_page(KEYWORD, page)
        if not html:
            break

        urls = extract_urls(html)
        if not urls:
            print(f"    本页无结果，可能已到末尾")
            break

        new_urls = [u for u in urls if u not in all_urls]
        print(f"    找到 {len(urls)} 个链接（新增 {len(new_urls)}）")
        all_urls.update(urls)

        # 温柔间隔
        import time
        time.sleep(1)

    print(f"\n  → 共获取 {len(all_urls)} 个文章 URL")

    if not all_urls:
        print("  ❌ 没有找到 URL，可能搜索页面结构有变化")
        print("  请手动打开以下链接，复制 URL：")
        print(f"  http://search.people.cn/s?keyword=一带一路")
        return

    # 保存 URL 列表
    url_file = "people_urls.txt"
    with open(url_file, "w", encoding="utf-8") as f:
        for url in sorted(all_urls):
            f.write(url + "\n")
    print(f"  → URL 列表已保存: {url_file}")

    # 传给 chinese_scraper 提取正文
    print(f"\n{'='*60}")
    print(f"  开始提取正文（调用 scrape_chinese）")
    print(f"{'='*60}")
    scrape_chinese(urls_file=url_file)

    print(f"\n  ✅ 完成！")


if __name__ == "__main__":
    main()
