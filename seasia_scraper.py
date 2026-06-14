"""
Global South / BRI 沿线英文媒体爬虫
===================================
通过 Google site 搜索统一采集，无需为每家适配独立搜索页面。

搜索策略：
  - 使用 Google 搜索 "site:domain.com \"Belt and Road\""
  - 解析搜索结果中的文章 URL
  - 逐一提取正文

来源覆盖 7 个区域、10 个国家（见 config.py GLOBAL_SOUTH_SOURCES）。
"""

import re
import json
from pathlib import Path
from urllib.parse import urlparse, urljoin

from bs4 import BeautifulSoup

from config import GLOBAL_SOUTH_SOURCES, FILES
from utils import (
    polite_get, polite_delay, extract_text, make_article,
    append_jsonl, read_jsonl,
)


# ── DuckDuckGo HTML 搜索参数 ──────────────────────
# 使用 DuckDuckGo 的 HTML 版（无 JavaScript 验证码，对自动化友好）
DDG_SEARCH_URL = (
    "https://html.duckduckgo.com/html/"
    "?q=site:{domain}+%22Belt+and+Road%22"
)
MAX_PAGES = 15        # 每来源最多搜索页数
MAX_ERRORS = 5        # 连续失败上限


def ddg_site_search(domain: str, max_pages: int = MAX_PAGES) -> list[str]:
    """
    使用 DuckDuckGo HTML 搜索获取指定域名下 BRI 相关文章 URL。

    DuckDuckGo 比 Google 对自动化请求更友好，不会出现验证码拦截。
    每页约 10-30 条结果，通过 s 参数翻页。

    返回: list[str]  去重后的文章 URL 列表
    """
    all_urls: set[str] = set()
    consecutive_errors = 0

    for page in range(max_pages):
        # DuckDuckGo 翻页通过 s= 参数传递偏移
        offset = page * 20
        url = DDG_SEARCH_URL.format(domain=domain)
        if page > 0:
            url += f"&s={offset}&dc={offset + 1}"

        try:
            resp = polite_get(url)
            soup = BeautifulSoup(resp.text, "lxml")
        except Exception as e:
            print(f"    [搜索页 {page+1} 失败] {e}")
            consecutive_errors += 1
            if consecutive_errors >= MAX_ERRORS:
                print(f"    连续 {MAX_ERRORS} 次失败，停止")
            break

        consecutive_errors = 0

        # DuckDuckGo HTML 搜索结果在 <a class="result__a"> 中
        # 或一般 <a> 标签中带数据
        found = 0
        for a_tag in soup.select("a.result__a"):
            href = a_tag.get("href", "")
            if domain in href and href.startswith("http"):
                clean = href.split("?")[0].rstrip("/")
                if clean not in all_urls:
                    all_urls.add(clean)
                    found += 1

        # 如果上面的选择器没找到，尝试所有外部链接
        if found == 0:
            for a_tag in soup.find_all("a", href=True):
                href = a_tag["href"]
                if domain in href and href.startswith("http"):
                    clean = href.split("?")[0].rstrip("/")
                    # 过滤掉非文章页面
                    if not any(skip in clean for skip in [
                        "google", "facebook", "twitter", "duckduckgo",
                        "accounts", "login", "signup",
                    ]):
                        if clean not in all_urls:
                            all_urls.add(clean)
                            found += 1

        if found == 0:
            print(f"    第 {page+1} 页无结果，可能已到末尾")
            break

        polite_delay()

    return list(all_urls)


def scrape_globalsouth_source(
    source_key: str,
    source_cfg: dict,
    max_pages: int = MAX_PAGES,
) -> list[dict]:
    """
    采集单个 Global South 来源。
    先跑 Google site 搜索获取 URL，再逐一提取正文。
    """
    name = source_cfg["name"]
    domain = source_cfg["domain"]
    out_path = FILES["seasia"]

    existing = read_jsonl(out_path)
    existing_urls = {a["url"] for a in existing}

    # 统计该来源已有篇数
    existing_source = [a for a in existing if a["source"] == name]
    print(f"  [{name}] 已有 {len(existing_source)} 篇")

    # 1) DuckDuckGo site 搜索（Google 会被验证码拦截）
    print(f"  [{name}] DuckDuckGo 搜索（{max_pages} 页）…")
    try:
        urls = ddg_site_search(domain, max_pages)
    except Exception as e:
        print(f"  [{name}] 搜索失败: {e}")
        return []

    # 过滤已有 URL
    new_urls = [u for u in urls if u not in existing_urls]
    print(f"  [{name}] 找到 {len(urls)} 个 URL，待采集 {len(new_urls)} 个")

    if not new_urls:
        print(f"  [{name}] 无新文章，跳过")
        return existing_source

    # 2) 逐篇提取
    articles = list(existing)
    success = 0
    fail = 0

    for i, url in enumerate(new_urls):
        if (i + 1) % 10 == 0:
            print(f"    进度: {i+1}/{len(new_urls)}（成功 {success}，失败 {fail}）")

        polite_delay()
        try:
            resp = polite_get(url)
            text = extract_text(url, resp.text)
            if not text:
                fail += 1
                continue

            # 提取标题
            soup = BeautifulSoup(resp.text, "lxml")
            title_tag = soup.find("h1")
            title = title_tag.get_text(strip=True) if title_tag else ""

            # 尝试提取日期
            date = None
            for meta in soup.find_all("meta"):
                m_name = (meta.get("name") or "").lower()
                if m_name in ("date", "publication_date", "publishdate"):
                    date = meta.get("content", "")[:10]
                    break
                if meta.get("property", "").lower() == "article:published_time":
                    date = meta.get("content", "")[:10]
                    break

            article = make_article(
                source=name,
                url=url,
                date=date,
                title=title,
                text=text,
                lang="en",
                category="seasia",
            )
            if article and article["url"] not in existing_urls:
                append_jsonl(out_path, article)
                articles.append(article)
                existing_urls.add(article["url"])
                success += 1

        except Exception as e:
            fail += 1
            if fail > 20 and success == 0:
                print(f"    连续失败过多，可能被屏蔽")
                break
            continue

    print(f"  [{name}] ✅ 新增 {success} 篇，失败 {fail} 篇")
    return articles


def scrape_all_globalsouth(sources: list[str] = None) -> list[dict]:
    """
    采集所有（或指定）Global South 来源。

    参数
    -----
    sources : list[str] | None
        来源 key 列表，如 ["pakistan_dawn", "india_hindu"]
        为 None 则采集所有配置的来源。
    """
    if sources is None:
        sources = list(GLOBAL_SOUTH_SOURCES.keys())

    print(f"\n{'='*60}")
    print(f"  Global South 英文媒体采集（{len(sources)} 个来源）")
    print(f"{'='*60}")

    # 打印来源概况
    for key in sources:
        if key in GLOBAL_SOUTH_SOURCES:
            cfg = GLOBAL_SOUTH_SOURCES[key]
            print(f"  · {cfg['name']}  ({cfg['region']} - {cfg['country']})")

    all_articles = []
    for key in sources:
        if key not in GLOBAL_SOUTH_SOURCES:
            print(f"\n  ⚠️ 未知来源: {key}，跳过")
            continue

        cfg = GLOBAL_SOUTH_SOURCES[key]
        print(f"\n{'─'*50}")
        print(f"  📍 {cfg['name']} ({cfg['country']})")
        print(f"{'─'*50}")

        try:
            articles = scrape_globalsouth_source(key, cfg)
            all_articles.extend(articles)
        except Exception as e:
            print(f"  ❌ {cfg['name']} 异常: {e}")

    # 合并去重
    from utils import deduplicate, write_jsonl
    merged = deduplicate(all_articles, key="id")
    write_jsonl(FILES["all_seasia"], merged)

    # 按来源统计
    src_counts = {}
    for a in merged:
        s = a.get("source", "unknown")
        src_counts[s] = src_counts.get(s, 0) + 1

    print(f"\n{'='*60}")
    print(f"  ✅ Global South 语料总计：{len(merged)} 篇（去重后）")
    print(f"{'='*60}")
    for src, cnt in sorted(src_counts.items(), key=lambda x: -x[1]):
        print(f"  {src}: {cnt} 篇")
    print()

    return merged


# ── 兼容旧接口 ──────────────────────────────────────
def scrape_all_seasia(sources: list[str] = None) -> list[dict]:
    """兼容旧名称：调用新的 Global South 采集。"""
    return scrape_all_globalsouth(sources)


if __name__ == "__main__":
    # 默认跑所有来源
    scrape_all_globalsouth()
