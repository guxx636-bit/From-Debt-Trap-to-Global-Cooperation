"""
BBC News 爬虫
=============
通过 BBC 搜索页面和文章页爬取 BRI 相关内容。

搜索URL: https://www.bbc.co.uk/search?q=%22Belt+and+Road%22&page=N

⚠️ 注意：BBC 搜索页面没有明确的总页数指示，
本爬虫最多爬取 MAX_PAGES 页后自动停止。
如果连续多页没有新文章，也会提前退出。
"""

import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from config import BBC_SEARCH_URL, FILES
from utils import (
    polite_get, polite_delay, extract_text, make_article,
    append_jsonl, read_jsonl,
)

# BBC 搜索最多爬取页数（BBC 搜索结果通常不超过 20 页）
# 设为 30 作为安全上限
MAX_PAGES = 30

# 连续多少页没有新文章链接就提前退出
STALE_LIMIT = 3


def get_article_links_from_search(page: int) -> list[str]:
    """从 BBC 搜索结果页提取文章链接。"""
    url = BBC_SEARCH_URL.format(page=page)
    resp = polite_get(url)
    soup = BeautifulSoup(resp.text, "lxml")

    links = set()
    # BBC 搜索结果中的文章链接包含 /news/ 路径
    # 同时过滤掉分类页、视频页等非文章链接
    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"]
        if not href:
            continue

        # 只取 /news/ 路径下的文章链接
        if "/news/" in href and not href.startswith("http"):
            full_url = urljoin("https://www.bbc.co.uk", href)
            links.add(full_url)
        elif "/news/" in href and href.startswith("http"):
            links.add(href)

    return list(links)


def scrape_bbc(resume: bool = True, max_pages: int = MAX_PAGES) -> list[dict]:
    """
    采集 BBC 上所有 BRI 相关文章。

    参数
    -----
    resume : bool      从中断处继续
    max_pages : int    最大搜索页数（默认 30，BBC 搜索通常不超过 20 页）

    返回
    -----
    list[dict]
    """
    existing = read_jsonl(FILES["bbc"])
    existing_urls = {a["url"] for a in existing}
    print(f"  已有 {len(existing)} 篇 BBC 文章")

    # 不用自动检测总页数（BBC 不显示 "Page X of Y"），
    # 直接按固定页数爬取
    total_pages = max_pages
    print(f"  最多搜索 {total_pages} 页，无新链接时提前停止")

    articles = list(existing)
    new_count = 0
    error_count = 0
    stale_count = 0  # 连续无新链接的页数

    for page in range(1, total_pages + 1):
        print(f"  搜索页 {page}/{total_pages} …")
        try:
            links = get_article_links_from_search(page)
        except Exception as e:
            print(f"  [搜索页 {page} 失败] {e}")
            error_count += 1
            if error_count > 3:
                print("  连续失败过多，停止")
                break
            polite_delay()
            continue

        error_count = 0
        print(f"    找到 {len(links)} 个链接")

        # 过滤出真正的新链接（不在已有数据中的）
        new_links = [url for url in links if url not in existing_urls]
        if not new_links:
            stale_count += 1
            print(f"    无新链接（第 {stale_count}/{STALE_LIMIT} 次）")
            if stale_count >= STALE_LIMIT:
                print(f"  连续 {STALE_LIMIT} 页无新链接，提前停止")
                break
            polite_delay()
            continue
        stale_count = 0  # 重置无新链接计数

        for link in new_links:
            polite_delay()
            try:
                resp = polite_get(link)
                text = extract_text(link, resp.text)
                if not text:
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
                        date = meta.get("content", "")
                        break
                    if meta.get("property", "").lower() == "article:published_time":
                        date = meta.get("content", "")[:10]
                        break

                article = make_article(
                    source="BBC News",
                    url=link,
                    date=date,
                    title=title,
                    text=text,
                    lang="en",
                    category="western",
                )
                if article and article["url"] not in existing_urls:
                    append_jsonl(FILES["bbc"], article)
                    articles.append(article)
                    existing_urls.add(article["url"])
                    new_count += 1
            except Exception as e:
                print(f"    [文章提取失败] {link[:80]} … {e}")
                continue

    print(f"  ✅ BBC 采集完成：新增 {new_count} 篇，共计 {len(articles)} 篇")
    return articles


if __name__ == "__main__":
    scrape_bbc(resume=True)
