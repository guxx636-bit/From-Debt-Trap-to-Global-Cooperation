"""
中文语料爬虫
============
通过 Google 搜索获取新华网、人民网、一带一路官网的 "一带一路" 文章 URL，
然后逐一提取正文。

⚠️ 注意：Google 搜索结果需要在有网络的环境下使用。如果遇到验证码，
   可以手动搜索并将 URL 列表保存后放入本脚本处理。
"""

import re
import time
from urllib.parse import urlparse, urljoin

from bs4 import BeautifulSoup

from config import GOOGLE_SITES_CN, GOOGLE_QUERY_CN, \
    GOOGLE_PAGES_PER_SITE, FILES
from utils import (
    polite_get, polite_delay, extract_text, make_article,
    append_jsonl, read_jsonl, contains_bri_keywords,
)


def google_search_urls(site: str, query: str, num_pages: int = 30) -> list[str]:
    """
    使用 Google 搜索获取指定站点上的文章 URL。

    参数
    -----
    site : str          要搜索的域名，如 "xinhuanet.com"
    query : str         搜索关键词
    num_pages : int     最大结果页数

    返回
    -----
    list[str]  文章 URL 列表
    """
    urls = set()
    start = 0

    for page in range(num_pages):
        search_url = (
            f"https://www.google.com/search"
            f"?q=site:{site}+{query}"
            f"&start={start}&hl=zh-CN"
        )
        print(f"  Google 搜索 {site} 第 {page+1}/{num_pages} 页 …")
        try:
            resp = polite_get(search_url)
            soup = BeautifulSoup(resp.text, "lxml")

            # Google 搜索结果链接在 <a> 中
            found = 0
            for a_tag in soup.find_all("a", href=True):
                href = a_tag["href"]
                # Google 的链接格式类似 /url?q=实际URL&...
                match = re.search(r"/url\?q=([^&]+)", href)
                if match:
                    actual_url = match.group(1)
                    if site in actual_url and not any(
                        skip in actual_url for skip in ["google", "youtube", "accounts"]
                    ):
                        urls.add(actual_url)
                        found += 1

            if found == 0:
                print(f"    本页无结果，可能已到末尾或遇到验证码")
                break

            start += 10
            polite_delay()

        except Exception as e:
            print(f"  [搜索失败] {e}")
            print(f"  提示：Google 可能触发了验证码，建议手动搜索后保存 URL 列表")
            break

    print(f"  从 {site} 共获得 {len(urls)} 个 URL")
    return list(urls)


def extract_article_info(url: str, html: str) -> tuple:
    """
    从中文新闻页提取标题和日期。
    返回 (title, date_str)。
    """
    soup = BeautifulSoup(html, "lxml")

    # 标题
    title = ""
    for sel in ["h1", "h2.article-title", ".article-title h1",
                 ".title h1", "head title"]:
        tag = soup.select_one(sel) if "." in sel or "#" in sel else soup.find(sel)
        if tag:
            title = tag.get_text(strip=True)
            break

    # 日期
    date_str = ""
    date_patterns = [
        r"(\d{4}-\d{2}-\d{2}\s*\d{2}:\d{2})",
        r"(\d{4}/\d{2}/\d{2}\s*\d{2}:\d{2})",
        r"(\d{4}年\d{1,2}月\d{1,2}日)",
    ]
    page_text = soup.get_text()
    for pat in date_patterns:
        match = re.search(pat, page_text)
        if match:
            date_str = match.group(1)
            break

    return title, date_str


def scrape_chinese(resume: bool = True, urls_file: str = None) -> list[dict]:
    """
    采集中文 BRI 相关文章。

    参数
    -----
    resume : bool        从中断处继续
    urls_file : str      可选：直接提供预存的 URL 列表文件（每行一个 URL）

    返回
    -----
    list[dict]
    """
    existing = read_jsonl(FILES["chinese"])
    existing_urls = {a["url"] for a in existing}
    print(f"  已有 {len(existing)} 篇中文文章")

    # Step 1: 获取 URL 列表
    all_urls = []
    if urls_file:
        with open(urls_file, "r") as f:
            all_urls = [line.strip() for line in f if line.strip()]
        print(f"  从 {urls_file} 读取了 {len(all_urls)} 个 URL")
    else:
        for site in GOOGLE_SITES_CN:
            polite_delay()
            urls = google_search_urls(site, GOOGLE_QUERY_CN, GOOGLE_PAGES_PER_SITE)
            all_urls.extend(urls)

    # 去除已经在数据中的
    new_urls = [u for u in all_urls if u not in existing_urls]
    print(f"  待采集新 URL: {len(new_urls)} 个（已跳过 {len(all_urls) - len(new_urls)} 个已有）")

    articles = list(existing)
    success = 0
    fail = 0

    for i, url in enumerate(new_urls):
        if (i + 1) % 50 == 0:
            print(f"  进度: {i+1}/{len(new_urls)}，成功 {success}，失败 {fail}")

        polite_delay()
        try:
            resp = polite_get(url)
            text = extract_text(url, resp.text)
            if not text:
                fail += 1
                continue

            title, date_raw = extract_article_info(url, resp.text)

            # 简单日期标准化
            date = None
            if date_raw:
                date = date_raw.replace("年", "-").replace("月", "-").replace("日", "")
                date = date.split(" ")[0] if " " in date else date

            article = make_article(
                source=urlparse(url).netloc,
                url=url,
                date=date,
                title=title,
                text=text,
                lang="zh-cn",
                category="chinese",
            )
            if article and article["url"] not in existing_urls:
                append_jsonl(FILES["chinese"], article)
                articles.append(article)
                existing_urls.add(article["url"])
                success += 1

        except Exception as e:
            fail += 1
            if fail > 20 and success == 0:
                print(f"  连续失败过多，可能被屏蔽。暂停采集。")
                break
            continue

    print(f"  ✅ 中文采集完成：新增 {success} 篇，失败 {fail} 篇，共计 {len(articles)} 篇")
    return articles


def manual_urls_mode():
    """
    辅助模式：如果你手动收集了 URL 列表（例如从百度搜索、或者从
    LexisNexis 中文数据库导出），可以将其保存为 text 文件，
    每行一个 URL，然后作为 urls_file 参数传入 scrape_chinese()。
    """
    print("""
    手动 URL 模式：
    1. 在浏览器中搜索 site:xinhuanet.com "一带一路"
    2. 将结果页面的文章 URL 复制并保存到一个文本文件
    3. 调用 scrape_chinese(urls_file="my_urls.txt")
    """)


if __name__ == "__main__":
    scrape_chinese(resume=True)
