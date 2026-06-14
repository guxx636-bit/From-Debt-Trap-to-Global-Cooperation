#!/usr/bin/env python3
"""
BRI 语料爬虫 — 主程序
=====================
按顺序采集各来源语料，最后合并为三个最终语料文件。

用法：
    # 1. 先注册 Guardian API Key 并填入 config.py
    # 2. 安装依赖
    pip install -r requirements.txt

    # 3. 采集所有来源
    python main.py

    # 4. 只采集部分来源
    python main.py --sources guardian,bbc,chinese,seasia
    python main.py --sources guardian       # 只采集 Guardian
"""

import argparse
import sys
from pathlib import Path

from config import FILES
from utils import read_jsonl, write_jsonl, deduplicate


def merge_final():
    """将各来源语料合并为三个最终文件：corpus_cn, corpus_en_west, corpus_en_seasia。"""
    print("\n" + "=" * 50)
    print("  合并最终语料文件 …")
    print("=" * 50)

    # 中文
    cn = read_jsonl(FILES["chinese"])
    cn = deduplicate(cn, key="id")
    write_jsonl(FILES["all_cn"], cn)
    print(f"  corpus_cn.jsonl      → {len(cn)} 篇")

    # 西方英文
    west = []
    for f in [FILES["guardian"], FILES["bbc"], FILES["nyt"]]:
        west.extend(read_jsonl(f))
    west = deduplicate(west, key="id")
    write_jsonl(FILES["all_west"], west)
    print(f"  corpus_en_west.jsonl  → {len(west)} 篇（Guardian + BBC + NYT）")

    # 东南亚英文
    seasia = read_jsonl(FILES["seasia"])
    seasia = deduplicate(seasia, key="id")
    write_jsonl(FILES["all_seasia"], seasia)
    print(f"  corpus_en_seasia.jsonl → {len(seasia)} 篇")

    print(f"\n  ✅ 总计：中文 {len(cn)} + 西方英文 {len(west)} + 东南亚英文 {len(seasia)} = {len(cn)+len(west)+len(seasia)} 篇")


def run_all(sources: list[str] | None = None):
    """运行采集流程。"""
    if sources is None or "guardian" in sources:
        print("\n" + "=" * 50)
        print("  1/5: Guardian")
        print("=" * 50)
        from guardian_scraper import scrape_guardian
        scrape_guardian(resume=True)

    if sources is None or "nyt" in sources:
        print("\n" + "=" * 50)
        print("  2/5: New York Times")
        print("=" * 50)
        from nyt_scraper import scrape_nyt
        scrape_nyt(resume=True)

    if sources is None or "bbc" in sources:
        print("\n" + "=" * 50)
        print("  3/5: BBC")
        print("=" * 50)
        from bbc_scraper import scrape_bbc
        scrape_bbc(resume=True)

    if sources is None or "chinese" in sources:
        print("\n" + "=" * 50)
        print("  4/5: 中文语料")
        print("=" * 50)
        from chinese_scraper import scrape_chinese
        scrape_chinese(resume=True)

    if sources is None or "seasia" in sources:
        print("\n" + "=" * 50)
        print("  5/5: Global South 英文媒体")
        print("=" * 50)
        from seasia_scraper import scrape_all_globalsouth
        scrape_all_globalsouth()

    # 合并
    merge_final()

    print("\n" + "=" * 50)
    print("  ✅ 全部完成！语料文件在 corpus_output/ 目录下")
    print("=" * 50)
    print(f"\n  三个最终文件：")
    for name, path in FILES.items():
        if name.startswith("all_"):
            print(f"    {path.name}")

    print(f"\n📋 统计摘要")
    print(f"  在 corpus_output/ 目录下运行以下命令查看行数：")
    print(f"    wc -l corpus_output/*.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BRI 语料爬虫")
    parser.add_argument(
        "--sources",
        type=str,
        default=None,
        help="指定采集来源，逗号分隔：guardian,bbc,chinese,seasia",
    )
    args = parser.parse_args()

    sources = args.sources.split(",") if args.sources else None
    run_all(sources)
