"""
BRI 语料爬虫 — 全局配置
==========================
所有可调节参数集中在此文件，方便复用和分享。
"""

import os
from pathlib import Path

# ── 输出目录 ─────────────────────────────────────────────
OUTPUT_DIR = Path(__file__).parent / "corpus_output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Guardian API ─────────────────────────────────────────
# 注册：https://open-platform.theguardian.com/access/
GUARDIAN_API_KEY = "N1G6uIcCkl1eNGGO0GaCF5sYnEJ9lv8gkimtyd3jcwnimbWv"   # ← 替换为你的 Key
GUARDIAN_QUERY = '"Belt and Road Initiative" OR "BRI"'
GUARDIAN_FROM_DATE = "2013-09-01"
GUARDIAN_TO_DATE = "2024-12-31"
GUARDIAN_PAGE_SIZE = 50    # 每页最大 50

# ── NYT API ─────────────────────────────────────────
# 注册：https://developer.nytimes.com/
NYT_API_KEY = "N1G6uIcCkl1eNGGO0GaCF5sYnEJ9lv8gkimtyd3jcwnimbWv"              # ← 填你注册到的 Key
NYT_QUERY = '"Belt and Road" OR "Belt and Road Initiative" OR BRI'
NYT_FROM_DATE = "2013-09-01"
NYT_TO_DATE = "2024-12-31"

# ── BBC 搜索 ─────────────────────────────────────────────
BBC_SEARCH_URL = (
    "https://www.bbc.co.uk/search"
    "?q=%22Belt+and+Road%22&page={page}"
)

# ── Google 搜索（用于中文语料）───────────────────────────
GOOGLE_SITES_CN = [
    "xinhuanet.com",
    "people.com.cn",
    "yidaiyilu.gov.cn",
]
GOOGLE_QUERY_CN = '"一带一路"'
GOOGLE_PAGES_PER_SITE = 30   # 每个站点爬取多少页结果

# ── 全球南方 / BRI 沿线英文媒体 ─────────────────────
# 全部通过 Google site 搜索采集，统一入口
GLOBAL_SOUTH_SOURCES = {
    "pakistan_dawn": {
        "name": "Dawn (Pakistan)",
        "domain": "dawn.com",
        "country": "巴基斯坦",
        "region": "南亚",
    },
    "india_hindu": {
        "name": "The Hindu (India)",
        "domain": "thehindu.com",
        "country": "印度",
        "region": "南亚",
    },
    "indonesia_jakarta_post": {
        "name": "Jakarta Post (Indonesia)",
        "domain": "thejakartapost.com",
        "country": "印尼",
        "region": "东南亚",
    },
    "malaysia_the_star": {
        "name": "The Star (Malaysia)",
        "domain": "thestar.com.my",
        "country": "马来西亚",
        "region": "东南亚",
    },
    "kenya_daily_nation": {
        "name": "Daily Nation (Kenya)",
        "domain": "nation.africa",
        "country": "肯尼亚",
        "region": "非洲",
    },
    "nigeria_this_day": {
        "name": "This Day (Nigeria)",
        "domain": "thisdaylive.com",
        "country": "尼日利亚",
        "region": "非洲",
    },
    "uae_gulf_news": {
        "name": "Gulf News (UAE)",
        "domain": "gulfnews.com",
        "country": "阿联酋",
        "region": "中东",
    },
    "kazakhstan_astana_times": {
        "name": "Astana Times (Kazakhstan)",
        "domain": "astanatimes.com",
        "country": "哈萨克斯坦",
        "region": "中亚",
    },
    "turkey_daily_sabah": {
        "name": "Daily Sabah (Turkey)",
        "domain": "dailysabah.com",
        "country": "土耳其",
        "region": "东欧/土耳其",
    },
    "argentina_buenos_aires_times": {
        "name": "Buenos Aires Times (Argentina)",
        "domain": "batimes.com.ar",
        "country": "阿根廷",
        "region": "拉美",
    },
}

# ── 爬取控制 ─────────────────────────────────────────────
MIN_DELAY = 1.5        # 最小请求间隔（秒）
MAX_DELAY = 3.5        # 最大请求间隔（秒）
REQUEST_TIMEOUT = 20   # 单次请求超时（秒）
MAX_RETRIES = 3        # 失败重试次数

# ── 文章质量过滤 ────────────────────────────────────────
MIN_TEXT_LENGTH = 200           # 最短有效正文（字符数）
BRI_KEYWORDS_EN = [
    "belt and road", "bri", "one belt one road", "obor",
    "belt & road", "belt-road",
]
BRI_KEYWORDS_CN = ["一带一路", "一带一路倡议", "丝路"]

# ── 数据文件命名 ─────────────────────────────────────────
FILES = {
    "guardian": OUTPUT_DIR / "guardian.jsonl",
    "bbc": OUTPUT_DIR / "bbc.jsonl",
    "nyt": OUTPUT_DIR / "nyt.jsonl",
    "chinese": OUTPUT_DIR / "chinese.jsonl",
    "seasia": OUTPUT_DIR / "seasia.jsonl",
    "all_west": OUTPUT_DIR / "corpus_en_west.jsonl",
    "all_seasia": OUTPUT_DIR / "corpus_en_seasia.jsonl",
    "all_cn": OUTPUT_DIR / "corpus_cn.jsonl",
}
