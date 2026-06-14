#!/usr/bin/env python3
"""
定性 Concordance 分析
======================
从原文中提取 "bri" 与关键语义词的上下文行，
生成供论文引用的对齐表（concordance table）。

用法：
    python3 concordance.py

输出：
    results/concordance_table.txt  — 可直接贴入论文的表格
"""

import json
import re
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
CORPUS_DIR = PROJECT_ROOT / "corpus_output"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGS_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGS_DIR.mkdir(exist_ok=True)

# ── 分析参数 ──

# 要比较的两个时间窗口（早期 vs 晚期）
WINDOW_EARLY = (2015, 2017)
WINDOW_LATE = (2021, 2023)
CONTEXT_WORDS = 15  # 关键词两侧各取多少个词

# 关注的语义维度及其英文关键词（在原文中检索）
AXIS_KEYWORDS = {
    "Cooperation-Conflict": {
        "positive": ["cooperation", "cooperative", "win-win", "partner",
                      "dialogue", "collaboration", "mutual"],
        "negative": ["conflict", "confrontation", "rivalry", "friction",
                      "dispute", "competition", "containment"],
    },
    "Development-Debt": {
        "positive": ["development", "growth", "prosperity", "progress",
                      "modernization", "infrastructure", "connectivity"],
        "negative": ["debt", "trap", "risk", "crisis", "burden",
                      "default", "unsustainable"],
    },
}

# 每个维度每窗口提取多少条
SAMPLES_PER_CELL = 12


def load_articles(filepath: Path, year_start: int, year_end: int) -> list[dict]:
    """加载语料并按年份过滤。"""
    if not filepath.exists():
        return []
    articles = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            art = json.loads(line)
            date = art.get("date", "")
            if date and date != "unknown":
                try:
                    y = int(date[:4])
                    if year_start <= y <= year_end:
                        articles.append(art)
                except (ValueError, IndexError):
                    continue
    return articles


def extract_concordance_lines(
    articles: list[dict],
    target_words: list[str],
    context_words: int = CONTEXT_WORDS,
    max_samples: int = SAMPLES_PER_CELL,
) -> list[dict]:
    """
    从文章中提取包含 target_words 且同时包含 "bri"/"belt" 的段落。

    返回每条包含:
      - "left": 关键词左侧上下文
      - "keyword": 匹配到的关键词
      - "right": 关键词右侧上下文
      - "source": 文章来源
      - "date": 文章日期
    """
    results = []
    target_pattern = re.compile(
        r"\b(" + "|".join(re.escape(w) for w in target_words) + r")\b",
        re.IGNORECASE,
    )
    bri_pattern = re.compile(r"\b(bri|belt and road)\b", re.IGNORECASE)

    for art in articles:
        text = art.get("text", "")
        title = art.get("title", "")
        source = art.get("source", "unknown")
        date = art.get("date", "unknown")
        full = f"{title}. {text}"

        # 检查是否包含 BRI 相关词
        if not bri_pattern.search(full):
            continue

        # 切句（按句号/换行分割）
        sentences = re.split(r"[.?!\n]+", full)

        for sent in sentences:
            sent = sent.strip().lower()
            if not sent or len(sent) < 20:
                continue

            # 检查是否包含目标关键词
            match = target_pattern.search(sent)
            if not match:
                continue

            keyword = match.group(1)
            start = max(0, match.start() - 50)
            end = min(len(sent), match.end() + 50)

            left = sent[start:match.start()].strip()
            right = sent[match.end():end].strip()
            kw = sent[match.start():match.end()]

            results.append({
                "left": left,
                "keyword": kw,
                "right": right,
                "source": source,
                "date": date,
                "axis_word": keyword,
            })

            if len(results) >= max_samples:
                return results

    return results


def run_concordance_analysis():
    """运行 Concordance 分析并输出表格。"""
    print(f"{'='*60}")
    print(f"  Concordance 定性分析")
    print(f"{'='*60}")

    # 使用英文西方语料
    corpus_file = CORPUS_DIR / "corpus_en_west.jsonl"
    if not corpus_file.exists():
        print(f"  ❌ 未找到语料: {corpus_file}")
        return

    report_lines = [
        "Concordance Analysis Table",
        "=" * 80,
        "",
        f"Early window: {WINDOW_EARLY[0]}-{WINDOW_EARLY[1]}  |  "
        f"Late window: {WINDOW_LATE[0]}-{WINDOW_LATE[1]}",
        "",
    ]

    for axis_name, poles in AXIS_KEYWORDS.items():
        report_lines.append(f"\n{'─' * 80}")
        report_lines.append(f"Axis: {axis_name}")
        report_lines.append(f"{'─' * 80}")

        for pole_label, keywords in [("Positive", poles["positive"]),
                                      ("Negative", poles["negative"])]:
            report_lines.append(f"\n  [{pole_label} pole — keywords: "
                                f"{', '.join(keywords[:4])} ...]")

            for win_label, (y_start, y_end) in [("Early", WINDOW_EARLY),
                                                  ("Late", WINDOW_LATE)]:
                articles = load_articles(corpus_file, y_start, y_end)
                lines = extract_concordance_lines(
                    articles, keywords,
                    max_samples=SAMPLES_PER_CELL,
                )

                report_lines.append(f"\n  --- {win_label} window "
                                    f"({y_start}-{y_end}, {len(articles)} articles) ---")
                if not lines:
                    report_lines.append("    (no matches found)")
                    continue

                for i, l in enumerate(lines, 1):
                    left = l["left"][-50:].rjust(50)
                    kw = l["keyword"].center(len(l["keyword"]) + 2)
                    right = l["right"][:50].ljust(50)
                    report_lines.append(
                        f"  {i:>2}. {left} {kw} {right}"
                    )

    # 保存
    out_path = RESULTS_DIR / "concordance_table.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"\n  ✅ Concordance 表已保存: {out_path}")
    print(f"     共 {len(report_lines)} 行")
    print(f"\n     你可以直接打开此文件，排版后放入论文附录。")


def main():
    run_concordance_analysis()


if __name__ == "__main__":
    main()
