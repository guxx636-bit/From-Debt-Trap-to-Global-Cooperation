"""
工具函数
========
爬虫公用的辅助函数：网络请求、延时、文本清洗、文件读写。
"""

import json
import time
import random
import re
import hashlib
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from config import (
    MIN_DELAY, MAX_DELAY, REQUEST_TIMEOUT,
    MAX_RETRIES, MIN_TEXT_LENGTH,
    BRI_KEYWORDS_EN, BRI_KEYWORDS_CN,
)

# ── 用户代理轮换 ─────────────────────────────────────
_ua = None
try:
    from fake_useragent import UserAgent
    _ua = UserAgent(min_percentage=5)
except ImportError:
    pass  # 没有 fake_useragent 就用备选 UA

_FALLBACK_UAS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
]


def random_ua() -> str:
    """返回一个随机桌面端 User-Agent（无需外部依赖）。"""
    if _ua is not None:
        return _ua.random
    return random.choice(_FALLBACK_UAS)


# ── 带延时的请求 ─────────────────────────────────────
_session = requests.Session()


def polite_get(url: str, **kwargs) -> requests.Response:
    """
    带延时、UA 轮换、重试的 GET 请求。

    参数
    -----
    url : str
    **kwargs : 传给 requests.get 的额外参数（headers, params 等）

    返回
    -----
    requests.Response
    """
    headers = kwargs.pop("headers", {})
    if "User-Agent" not in headers:
        headers["User-Agent"] = random_ua()

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = _session.get(
                url,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
                **kwargs,
            )
            if resp.status_code == 200:
                return resp
            elif resp.status_code in (429, 503):
                wait = 10 * attempt
                print(f"  [429/503] 等待 {wait}s (尝试 {attempt}/{MAX_RETRIES}) …")
                time.sleep(wait)
                continue
            else:
                print(f"  [HTTP {resp.status_code}] {url}")
                resp.raise_for_status()
        except requests.RequestException as e:
            print(f"  [请求失败 尝试 {attempt}/{MAX_RETRIES}] {e}")
            if attempt < MAX_RETRIES:
                time.sleep(5 * attempt)
            else:
                raise
    raise RuntimeError(f"已达最大重试次数: {url}")


def polite_delay():
    """随机延时，模拟人类浏览行为"""
    time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))


# ── 文本清洗 ─────────────────────────────────────────
def clean_text(text: str) -> str:
    """移除多余空白、特殊字符，保留基本标点。"""
    text = re.sub(r"\s+", " ", text)          # 合并空白
    text = re.sub(r"[^\w\s一-鿿。，！？、；：""''（）【】《》.,!?-]", "", text)
    text = text.strip()
    return text


def extract_with_trafilatura(html: str) -> str | None:
    """使用 trafilatura 从 HTML 中提取正文（优先尝试）。"""
    try:
        import trafilatura
        text = trafilatura.extract(html, output_format="txt", include_links=False)
        return text.strip() if text else None
    except ImportError:
        return None


def extract_with_newspaper(url: str) -> str | None:
    """使用 newspaper3k 从 URL 提取正文。"""
    try:
        from newspaper import Article
        article = Article(url)
        article.download()
        article.parse()
        return article.text.strip() if article.text else None
    except Exception as e:
        print(f"  [newspaper 失败] {e}")
        return None


def extract_with_bs(html: str, url_hint: str = "") -> str | None:
    """使用 BeautifulSoup 提取正文（fallback 方法）。"""
    soup = BeautifulSoup(html, "lxml")
    # 移除无用标签
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    # 尝试常见正文容器
    candidates = [
        soup.find("article"),
        soup.find("div", class_=re.compile(r"article|content|story|body|text|main", re.I)),
        soup.find("main"),
    ]
    for c in candidates:
        if c:
            text = c.get_text(separator=" ", strip=True)
            if len(text) >= MIN_TEXT_LENGTH:
                return text
    # 最后：全页文本
    return soup.get_text(separator=" ", strip=True) or None


def extract_text(url: str, html: str = None) -> str | None:
    """
    多引擎正文提取，按 trafilatura → newspaper → bs 顺序尝试。
    """
    if html:
        text = extract_with_trafilatura(html)
        if text and len(text) >= MIN_TEXT_LENGTH:
            return text
        text = extract_with_bs(html, url)
        if text and len(text) >= MIN_TEXT_LENGTH:
            return text
    text = extract_with_newspaper(url)
    if text and len(text) >= MIN_TEXT_LENGTH:
        return text
    return None


# ── 关键词检查 ───────────────────────────────────────
def contains_bri_keywords(text: str, lang: str = "en") -> bool:
    """检查文本是否包含 BRI 相关关键词。"""
    text_lower = text.lower()
    if lang == "cn":
        return any(kw in text for kw in BRI_KEYWORDS_CN)
    return any(kw in text_lower for kw in BRI_KEYWORDS_EN)


# ── 语言检测 ─────────────────────────────────────────
def detect_lang(text: str) -> str | None:
    """返回 'en' / 'zh-cn' / None"""
    try:
        from langdetect import detect
        return detect(text)
    except ImportError:
        return None
    except Exception:
        return None


# ── 日期解析 ─────────────────────────────────────────
def parse_date(date_str: str) -> str | None:
    """
    尝试多种常见日期格式，返回 YYYY-MM-DD 或 None。
    """
    patterns = [
        r"(\d{4}-\d{2}-\d{2})",
        r"(\d{4}/\d{2}/\d{2})",
        r"(\d{1,2}\s+\w+\s+\d{4})",
        r"(\w+\s+\d{1,2},?\s+\d{4})",
        r"(\d{4}年\d{1,2}月\d{1,2}日)",
    ]
    for pat in patterns:
        match = re.search(pat, date_str)
        if match:
            try:
                dt = match.group(1)
                # 中文日期
                if "年" in dt:
                    dt = dt.replace("年", "-").replace("月", "-").replace("日", "")
                # 英文月份
                for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%B %d %Y", "%d %b %Y", "%b %d %Y"):
                    try:
                        return datetime.strptime(dt, fmt).strftime("%Y-%m-%d")
                    except ValueError:
                        continue
            except Exception:
                continue
    return None


# ── URL 指纹（用于去重） ──────────────────────────────
def url_fingerprint(url: str) -> str:
    """对 URL 取 MD5 指纹，作为唯一标识。"""
    # 移除末尾的 / 和 query params 中的空值
    clean = url.rstrip("/")
    return hashlib.md5(clean.encode("utf-8")).hexdigest()


# ── JSONL 读写 ────────────────────────────────────────
def read_jsonl(path: Path | str) -> list[dict]:
    """读取 JSONL 文件，返回 list of dict。"""
    path = Path(path)
    if not path.exists():
        return []
    articles = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                articles.append(json.loads(line))
    return articles


def append_jsonl(path: Path | str, article: dict):
    """单条追加到 JSONL 文件。"""
    path = Path(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(article, ensure_ascii=False) + "\n")


def write_jsonl(path: Path | str, articles: list[dict]):
    """覆盖写入 JSONL 文件。"""
    path = Path(path)
    with open(path, "w", encoding="utf-8") as f:
        for art in articles:
            f.write(json.dumps(art, ensure_ascii=False) + "\n")


# ── 去重 ──────────────────────────────────────────────
def deduplicate(articles: list[dict], key: str = "id") -> list[dict]:
    """按指定 key 去重（保留最后一次出现）。"""
    seen = set()
    result = []
    for art in articles:
        k = art.get(key, "")
        if k not in seen:
            seen.add(k)
            result.append(art)
    return result


# ── Article builder ──────────────────────────────────
def make_article(source: str, url: str, date: str | None,
                 title: str, text: str, lang: str,
                 category: str = "western") -> dict | None:
    """
    构建标准格式的文章字典。如果正文太短或缺失则返回 None。
    """
    text = clean_text(text) if text else ""
    title_clean = clean_text(title) if title else ""

    if not text or len(text) < MIN_TEXT_LENGTH:
        return None

    return {
        "id": url_fingerprint(url),
        "source": source,
        "url": url,
        "date": date or "unknown",
        "title": title_clean,
        "text": text,
        "language": lang,
        "category": category,
    }
