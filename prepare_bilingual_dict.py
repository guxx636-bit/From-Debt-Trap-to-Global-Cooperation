#!/usr/bin/env python3
"""
双语词典准备工具
================
为 Procrustes 跨语言对齐准备双语种子词典。

工作流：
  1. 自动下载 MUSE EN-ZH 基础词典（15k 词对）
  2. 从中文语料提取与"一带一路"高频共现词（候选）
  3. 从英文语料提取与 "BRI/Belt and Road" 高频共现词（候选）
  4. 输出候选词文件，供人工筛选 + 填入翻译
  5. 合并 MUSE + 人工种子词对 → 最终的 bilingual_dictionary.txt

用法：
    # 完整流程
    python prepare_bilingual_dict.py

    # 仅下载 MUSE
    python prepare_bilingual_dict.py --step muse

    # 仅做共现分析（需要先有语料）
    python prepare_bilingual_dict.py --step cooccurrence

    # 合并词典（在人工筛选完成后）
    python prepare_bilingual_dict.py --step merge

输出文件（全部在 project_root/dicts/ 目录下）：
    muse_en_zh.txt              MUSE 原始词典（EN-ZH，~15k 对）
    candidate_bri_zh.txt        中文候选词（top-200 共现词）
    candidate_bri_en.txt        英文候选词（top-200 共现词）
    bri_seed_pairs_manual.txt   人工种子词对（你手动填入翻译）
    bilingual_dictionary.txt    最终合并词典（MUSE + 人工种子）
"""

import argparse
import gzip
import os
import re
import shutil
import sys
import urllib.request
from collections import Counter
from pathlib import Path

# ── 第三方依赖（带友好提示） ──────────────────────────
try:
    import jieba
    import jieba.analyse
except ImportError:
    jieba = None

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# ── 路径 ────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
CORPUS_DIR = PROJECT_ROOT / "corpus_output"
DICT_DIR   = PROJECT_ROOT / "dicts"
DICT_DIR.mkdir(exist_ok=True)

# MUSE 下载（多个备用源，顺序尝试）
MUSE_URLS = [
    "https://dl.fbaipublicfiles.com/arrival/dictionaries.tar.gz",   # 主源
    "https://dl.fbaipublicfiles.com/muse/align.tar.gz",              # 备用源
]
MUSE_TGZ = DICT_DIR / "dictionaries.tar.gz"
MUSE_TMP = DICT_DIR / "align_tmp"
MUSE_OUT = DICT_DIR / "muse_en_zh.txt"

# 共现分析输出
CANDIDATE_CN = DICT_DIR / "candidate_bri_zh.txt"
CANDIDATE_EN = DICT_DIR / "candidate_bri_en.txt"

# 人工种子（你手动填入翻译后，这个文件就是输入）
MANUAL_SEEDS = DICT_DIR / "bri_seed_pairs_manual.txt"

# 最终产物
FINAL_DICT   = DICT_DIR / "bilingual_dictionary.txt"

# ── 共现分析参数 ────────────────────────────────────
CN_TARGET_WORDS  = ["一带一路"]
EN_TARGET_WORDS  = ["belt and road", "bri", "one belt one road"]
CN_WINDOW_SIZE   = 7   # 中文每侧取 7 个词 ≈ 15 字窗口
EN_WINDOW_SIZE   = 10  # 英文每侧取 10 个词
TOP_N            = 200

# ── HTML 残留噪声词（过滤掉清洗不干净的标签残余） ───
NOISE_WORDS = {
    "div", "span", "class", "href", "https", "http", "www", "com",
    "org", "net", "html", "body", "article", "section", "header",
    "footer", "nav", "main", "aside", "script", "style", "meta",
    "img", "src", "alt", "width", "height", "li", "ul", "ol", "br",
    "amp", "quot", "nbsp", "gt", "lt", "theguardian", "guardian",
    "bbccouk", "co", "uk",
}


# ── BRI 领域停用词（过滤掉无意义的高频共现词） ─────────
CN_STOP = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人",
    "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去",
    "你", "会", "着", "没有", "看", "好", "自己", "这", "他", "她",
    "它", "们", "那", "些", "什么", "而", "与", "及", "或", "等",
    "对", "从", "被", "把", "向", "让", "给", "为", "以", "但",
    "能", "可", "将", "已", "还", "又", "再", "才", "更", "最",
    "之", "所", "其", "中", "年", "月", "日", "时",
}

EN_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can",
    "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above",
    "below", "between", "and", "but", "or", "nor", "not", "so",
    "yet", "both", "either", "neither", "each", "every", "all",
    "any", "few", "more", "most", "other", "some", "such", "no",
    "only", "own", "same", "this", "that", "these", "those",
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "he", "him", "his",
    "she", "her", "hers", "it", "its", "they", "them", "their",
    "theirs", "what", "which", "who", "whom", "whose",
    "is", "it's", "that's", "there", "here", "when", "where",
    "why", "how", "about", "up", "out", "if", "then", "than",
    "also", "very", "just", "now",
}


# ═══════════════════════════════════════════════════════
#  第 1 步：下载 MUSE EN-ZH 词典
# ═══════════════════════════════════════════════════════

def download_muse_dict() -> Path:
    """
    下载 MUSE 对齐词典包，提取 EN-ZH 词典。

    策略：
    - 如果本地已有 muse_en_zh.txt → 跳过
    - 否则尝试多个下载源 → 解压 → 提取 en-zh 词对
    """
    if MUSE_OUT.exists():
        word_count = len(open(MUSE_OUT, encoding="utf-8").readlines())
        print(f"  ✅ MUSE EN-ZH 词典已存在（{word_count} 对）: {MUSE_OUT}")
        return MUSE_OUT

    # 尝试多个下载源
    last_error = None
    for url in MUSE_URLS:
        print(f"  ↓ 尝试下载: {url}")
        try:
            _download_with_progress(url, MUSE_TGZ)
            last_error = None
            break
        except Exception as e:
            last_error = e
            print(f"  ⚠️ 该源失败: {e}")
            # 清除不完整的下载
            MUSE_TGZ.unlink(missing_ok=True)
            continue

    if last_error is not None:
        print(f"  ┌{'─'*60}┐")
        print(f"  │ 所有下载源都失败了。                              │")
        print(f"  │                                                   │")
        print(f"  │ 方案 A（推荐，约 8MB）：                           │")
        print(f"  │  浏览器打开:                                      │")
        print(f"  │  https://dl.fbaipublicfiles.com/arrival/          │")
        print(f"  │    dictionaries.tar.gz                            │")
        print(f"  │  解压 → 找到 en-zh.txt → 重命名为 muse_en_zh.txt │")
        print(f"  │  放入:                                            │")
        print(f"  │  {str(MUSE_OUT)}│")
        print(f"  │                                                   │")
        print(f"  │ 方案 B（git clone MUSE 仓库，约 60MB）：            │")
        print(f"  │  git clone https://github.com/facebookresearch/   │")
        print(f"  │    MUSE.git                                       │")
        print(f"  │  cd MUSE/data                                     │")
        print(f"  │  ./get_evaluation.sh                              │")
        print(f"  │  找到 en-zh.txt → 复制到 dicts/ 目录              │")
        print(f"  │                                                   │")
        print(f"  │ 完成后重新运行:                                    │")
        print(f"  │  python3 prepare_bilingual_dict.py --step merge   │")
        print(f"  └{'─'*60}┘")
        return MUSE_OUT

    # 解压
    print(f"  ↓ 解压词典包 …")
    try:
        import tarfile
        with tarfile.open(MUSE_TGZ, "r:gz") as tar:
            tar.extractall(path=MUSE_TMP)
    except Exception as e:
        print(f"  ❌ 解压失败: {e}")
        return MUSE_OUT

    # 提取 EN-ZH
    en_zh_src = MUSE_TMP / "align" / "en-zh.txt"
    if not en_zh_src.exists():
        # 也可能在其他路径，尝试查找
        found = list(MUSE_TMP.rglob("en-zh.txt"))
        if found:
            en_zh_src = found[0]
        else:
            print(f"  ❌ 未找到 en-zh.txt，请手动从解压包中提取")
            return MUSE_OUT

    # 复制并清理
    with open(en_zh_src, "r", encoding="utf-8") as f_in:
        pairs = f_in.readlines()

    # 去重、去除空行
    seen = set()
    clean_pairs = []
    for line in pairs:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            en, zh = parts[0], " ".join(parts[1:])
            key = (en.lower(), zh)
            if key not in seen:
                seen.add(key)
                clean_pairs.append(f"{en}\t{zh}")

    with open(MUSE_OUT, "w", encoding="utf-8") as f_out:
        f_out.write("\n".join(clean_pairs))

    # 清理临时文件
    shutil.rmtree(MUSE_TMP, ignore_errors=True)
    MUSE_TGZ.unlink(missing_ok=True)

    print(f"  ✅ MUSE EN-ZH 词典已保存: {MUSE_OUT}")
    print(f"    共 {len(clean_pairs)} 对（去重后）")
    return MUSE_OUT


def _download_with_progress(url: str, dest: Path):
    """下载文件，带进度条。"""
    if tqdm:
        def reporthook(block_num, block_size, total_size):
            if pbar is None:
                return
            pbar.total = total_size
            pbar.update(block_size)
        pbar = tqdm(unit="B", unit_scale=True, desc="  Downloading")
        urllib.request.urlretrieve(url, dest, reporthook)
        pbar.close()
    else:
        urllib.request.urlretrieve(url, dest)


# ═══════════════════════════════════════════════════════
#  第 2 步：共现分析
# ═══════════════════════════════════════════════════════

def load_jsonl(path: Path) -> list[dict]:
    """读取 JSONL 语料文件。"""
    if not path.exists():
        print(f"  ⚠️ 文件不存在: {path}")
        return []
    articles = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                articles.append(json.loads(line))
    return articles


def tokenize_cn(text: str) -> list[str]:
    """中文分词（使用 jieba）。"""
    if jieba is None:
        print("  ❌ jieba 未安装。请运行: pip install jieba")
        return []
    # 添加 BRI 领域自定义词典
    for word in ["一带一路", "共商共建共享", "人类命运共同体", "丝绸之路",
                  "百年未有之大变局", "互联互通", "南南合作", "全球治理",
                  "新型国际关系", "高质量发展"]:
        jieba.add_word(word)
    return list(jieba.cut(text))


def tokenize_en(text: str) -> list[str]:
    """英文分词（基于空格和标点）。"""
    text = text.lower()
    # 移除 HTML 标签残留
    text = re.sub(r"<[^>]+>", " ", text)
    # 断开 URL 式拼接（如 "hrefhttpswww" → 各成分单独出现）
    text = re.sub(r"hrefhttps?www", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    # 保留连字符词，移除其他标点
    text = re.sub(r"[^\w\s\-']", " ", text)
    tokens = text.split()
    # 过滤噪声词
    return [t for t in tokens if t not in NOISE_WORDS and len(t) >= 3]


def extract_cooccurrence(
    articles: list[dict],
    target_words: list[str],
    tokenize_fn,
    window_size: int,
    stop_words: set,
    lang_label: str,
    top_n: int = TOP_N,
) -> list[tuple[str, int]]:
    """
    从语料中提取与目标词共现的高频词。

    返回 [(word, count), ...] 按频率降序。
    """
    if not articles:
        print(f"  ⚠️ {lang_label}: 语料为空，跳过")
        return []

    # 为英文目标词构建正则（匹配 multi-word 短语）
    target_patterns = [re.compile(re.escape(t), re.IGNORECASE) for t in target_words]

    counter: Counter = Counter()
    total_articles = len(articles)
    processed = 0

    iterator = tqdm(articles, desc=f"  {lang_label} 共现分析") if tqdm else articles

    for art in iterator:
        text = art.get("text", "")
        title = art.get("title", "")
        full_text = f"{title} {title} {text}"  # 标题加权重复一次

        tokens = tokenize_fn(full_text)
        if not tokens:
            continue

        processed += 1

        # 将 token 序列转为字符串用于模式匹配
        if lang_label == "中文":
            # 中文：jieba 分词后每个词是一个 token
            text_for_search = " ".join(tokens)
        else:
            text_for_search = " ".join(tokens)

        # 定位每个目标词的出现位置
        for pattern in target_patterns:
            for match in pattern.finditer(" ".join(tokens)):
                # 把匹配位置映射回 token 索引（粗略估算）
                matched_text = match.group().lower()
                match_tokens = matched_text.split()

                # 在 token 列表中找匹配
                for i in range(len(tokens)):
                    # 检查从 i 开始的连续 tokens 是否匹配
                    end = i + len(match_tokens)
                    if end > len(tokens):
                        continue
                    candidate = " ".join(tokens[i:end]).lower()
                    if candidate == matched_text:
                        # 取窗口内的词
                        start = max(0, i - window_size)
                        end_window = min(len(tokens), end + window_size)

                        for j in range(start, end_window):
                            if j >= i and j < end:
                                continue  # 跳过目标词本身
                            word = tokens[j].lower().strip("'-")
                            if len(word) < 2:
                                continue
                            if word in stop_words:
                                continue
                            if word in [t.lower() for t in target_words]:
                                continue
                            counter[word] += 1
                        break

    print(f"  {lang_label}: 处理 {processed}/{total_articles} 篇文章, "
          f"共现词表大小: {len(counter)}")

    return counter.most_common(top_n)


def run_cooccurrence_analysis():
    """运行中英文共现分析，输出候选词文件。"""
    if jieba is None:
        print("  ⚠️ jieba 未安装, 中文共现分析将跳过。")
        print("  请运行: pip install jieba")

    # ── 中文 ──
    cn_path = CORPUS_DIR / "corpus_cn.jsonl"
    cn_articles = load_jsonl(cn_path)
    if cn_articles:
        print(f"\n{'='*60}")
        print("  中文共现分析")
        print(f"{'='*60}")
        cn_candidates = extract_cooccurrence(
            cn_articles, CN_TARGET_WORDS,
            tokenize_cn, CN_WINDOW_SIZE, CN_STOP, "中文",
        )
        _write_candidates(CANDIDATE_CN, cn_candidates)
        print(f"  → 中文候选词已保存: {CANDIDATE_CN}")
    else:
        print(f"  ⚠️ 中文语料为空，请先运行爬虫采集")

    # ── 英文（合并西方 + 东南亚） ──
    en_paths = [
        CORPUS_DIR / "corpus_en_west.jsonl",
        CORPUS_DIR / "corpus_en_seasia.jsonl",
    ]
    en_articles = []
    for p in en_paths:
        en_articles.extend(load_jsonl(p))

    if en_articles:
        print(f"\n{'='*60}")
        print("  英文共现分析")
        print(f"{'='*60}")
        en_candidates = extract_cooccurrence(
            en_articles, EN_TARGET_WORDS,
            tokenize_en, EN_WINDOW_SIZE, EN_STOP, "英文",
        )
        _write_candidates(CANDIDATE_EN, en_candidates)
        print(f"  → 英文候选词已保存: {CANDIDATE_EN}")
    else:
        print(f"  ⚠️ 英文语料为空，请先运行爬虫采集")


def _write_candidates(path: Path, candidates: list[tuple[str, int]]):
    """将候选词列表写入文件（带编号和频率）。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write("# 序号\t词\t频次\n")
        f.write("#" + "=" * 40 + "\n")
        for i, (word, count) in enumerate(candidates, 1):
            f.write(f"{i}\t{word}\t{count}\n")


# ═══════════════════════════════════════════════════════
#  第 3 步：人工种子词对模板
# ═══════════════════════════════════════════════════════

def create_manual_seed_template():
    """创建人工种子词对模板文件（如果不存在）。"""
    if MANUAL_SEEDS.exists():
        print(f"  ℹ️ 人工种子文件已存在: {MANUAL_SEEDS}")
        print(f"    请直接编辑该文件，然后运行: python prepare_bilingual_dict.py --step merge")
        return

    # 预先填充一些 BRI 领域已知的典型词对
    known_pairs = [
        # (中文, 英文)
        ("基础设施", "infrastructure"),
        ("互联互通", "connectivity"),
        ("共商共建共享", "extensive consultation joint contribution shared benefits"),
        ("债务陷阱", "debt trap"),
        ("地缘政治", "geopolitics"),
        ("命运共同体", "community with shared future"),
        ("丝绸之路", "silk road"),
        ("海上丝绸之路", "maritime silk road"),
        ("互利共赢", "mutual benefit"),
        ("合作共赢", "win-win cooperation"),
        ("双赢", "win-win"),
        ("多边主义", "multilateralism"),
        ("自由贸易", "free trade"),
        ("贸易战", "trade war"),
        ("零和博弈", "zero-sum game"),
        ("全球治理", "global governance"),
        ("发展道路", "development path"),
        ("新型大国关系", "new type of major-power relations"),
        ("发展中国家", "developing country"),
        ("新兴市场", "emerging market"),
        ("全球化", "globalization"),
        ("去全球化", "deglobalization"),
        ("软实力", "soft power"),
        ("硬实力", "hard power"),
        ("战略对接", "strategic alignment"),
        ("产能合作", "production capacity cooperation"),
        ("产能过剩", "overcapacity"),
        ("投资", "investment"),
        ("融资", "financing"),
        ("贷款", "loan"),
        ("援助", "aid"),
        ("债务", "debt"),
        ("可持续", "sustainable"),
        ("透明度", "transparency"),
        ("腐败", "corruption"),
        ("治理", "governance"),
        ("规则", "rules"),
        ("标准", "standards"),
        ("项目", "project"),
        ("港口", "port"),
        ("铁路", "railway"),
        ("公路", "highway"),
        ("管道", "pipeline"),
        ("能源", "energy"),
        ("数字经济", "digital economy"),
        ("绿色发展", "green development"),
        ("气候变化", "climate change"),
        ("公共卫生", "public health"),
        ("疫情防控", "epidemic prevention"),
        ("疫苗", "vaccine"),
        ("人文交流", "people-to-people exchange"),
        ("文明互鉴", "mutual learning among civilizations"),
        ("和平发展", "peaceful development"),
        ("安全", "security"),
        ("主权", "sovereignty"),
        ("不干涉内政", "non-interference"),
        ("国际秩序", "international order"),
        ("国际法", "international law"),
        ("联合国", "united nations"),
        ("世贸组织", "wto"),
        ("亚投行", "aiib"),
        ("丝路基金", "silk road fund"),
        ("金砖国家", "brics"),
        ("上海合作组织", "shanghai cooperation organization"),
        ("亚太", "asia-pacific"),
        ("印太", "indo-pacific"),
        ("南中国海", "south china sea"),
        ("一带一路倡议", "belt and road initiative"),
        ("高质量", "high-quality"),
        ("第三方市场合作", "third-party market cooperation"),
        ("蓝色经济", "blue economy"),
        ("数字丝绸之路", "digital silk road"),
        ("健康丝绸之路", "health silk road"),
        ("绿色丝绸之路", "green silk road"),
        ("空中丝绸之路", "air silk road"),
        ("冰上丝绸之路", "polar silk road"),
        ("人类命运共同体", "community with shared future for mankind"),
        ("和平", "peace"),
        ("发展", "development"),
        ("合作", "cooperation"),
        ("共赢", "mutual benefit"),
        ("开放", "openness"),
        ("包容", "inclusiveness"),
        ("改革", "reform"),
        ("开放型世界经济", "open world economy"),
        ("一带一路国际合作高峰论坛", "belt and road forum for international cooperation"),
        ("进博会", "china international import expo"),
        ("外商投资法", "foreign investment law"),
        ("负面清单", "negative list"),
        ("营商环境", "business environment"),
        ("知识产权", "intellectual property"),
        ("中国制造2025", "made in china 2025"),
        ("双循环", "dual circulation"),
        ("共同富裕", "common prosperity"),
        ("小康社会", "moderately prosperous society"),
        ("中国式现代化", "chinese-style modernization"),
        ("伟大复兴", "great rejuvenation"),
        ("中国梦", "chinese dream"),
        ("百年未有之大变局", "profound changes unseen in a century"),
    ]

    with open(MANUAL_SEEDS, "w", encoding="utf-8") as f:
        f.write("# BRI 领域人工种子词对\n")
        f.write(f"# 每行格式: 中文词[TAB]英文翻译\n")
        f.write(f"# 已预填 {len(known_pairs)} 对基础词条\n")
        f.write(f"# ── 你可以:\n")
        f.write(f"#  1. 从候选词文件中挑选补充\n")
        f.write(f"#  2. 删除不需要的词对\n")
        f.write(f"#  3. 修改翻译使其更符合你的语料语境\n")
        f.write(f"# ── 完成后运行:\n")
        f.write(f"#    python prepare_bilingual_dict.py --step merge\n")
        f.write(f"#{'='*70}\n")
        for zh, en in known_pairs:
            f.write(f"{zh}\t{en}\n")

    print(f"  ✅ 人工种子模板已创建: {MANUAL_SEEDS}")
    print(f"    预填 {len(known_pairs)} 对基础词条，建议你:")
    print(f"    1. 查看 candidate_bri_zh.txt / candidate_bri_en.txt")
    print(f"    2. 从高频共现词中挑 30-60 对补充进去")
    print(f"    3. 删除不准确的词对")
    print(f"    4. 运行: python prepare_bilingual_dict.py --step merge")


# ═══════════════════════════════════════════════════════
#  第 4 步：合并词典
# ═══════════════════════════════════════════════════════

def merge_dicts():
    """合并 MUSE 词典 + 人工种子词对 → 最终 bilingual_dictionary.txt。"""
    # ── 加载人工种子 ──
    if not MANUAL_SEEDS.exists():
        print(f"  ❌ 人工种子文件不存在: {MANUAL_SEEDS}")
        print(f"     请先运行 --step cooccurrence 然后编辑种子文件")
        return

    manual = {}
    with open(MANUAL_SEEDS, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                zh = parts[0].strip()
                en = parts[1].strip().lower()
                if zh and en:
                    manual[zh] = en

    print(f"  ℹ️ 人工种子词对: {len(manual)} 对")

    # ── 加载 MUSE 词典 ──
    muse_pairs = []
    if MUSE_OUT.exists():
        with open(MUSE_OUT, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # MUSE 原始文件是空格分隔的，但下载函数会转成制表符
                # 两种格式都兼容
                if "\t" in line:
                    parts = line.split("\t")
                else:
                    parts = line.split()
                if len(parts) >= 2:
                    en = parts[0].strip().lower()
                    zh = parts[-1].strip()  # 取最后一部分（中文可能有空格）
                    # 过滤掉同语言伪词对（如 "pryer pryer"）
                    if en and zh and en != zh and not en.isdigit():
                        muse_pairs.append((en, zh))
        print(f"  ℹ️ MUSE 词典: {len(muse_pairs)} 对")
    else:
        print(f"  ⚠️ MUSE 词典不存在，仅使用人工种子")
        print(f"    建议运行: python prepare_bilingual_dict.py --step muse")

    # ── 人工种子覆盖：如果在 MUSE 中存在同样中文词，用人工替换 ──
    final_pairs = []
    mused_zh = set()

    for en, zh in muse_pairs:
        if zh in manual:
            # 用人工翻译覆盖 MUSE 翻译
            if manual[zh].lower() != en:
                print(f"    ↩ 覆盖: {zh}  ({en} → {manual[zh]})")
            final_pairs.append((manual[zh].lower(), zh))
            mused_zh.add(zh)
        else:
            final_pairs.append((en, zh))

    # 添加 MUSE 中没有的人工种子
    for zh, en in sorted(manual.items(), key=lambda x: -len(x[0])):
        if zh not in mused_zh:
            print(f"    ⊕ 新增: {zh}  →  {en}")
            final_pairs.append((en.lower(), zh))

    # ── 去重并写文件 ──
    seen = set()
    deduped = []
    for en, zh in final_pairs:
        key = (en, zh)
        if key not in seen:
            seen.add(key)
            deduped.append((en, zh))

    with open(FINAL_DICT, "w", encoding="utf-8") as f:
        f.write("# 双语词典（MUSE EN-ZH + BRI 领域种子）\n")
        f.write(f"# 总词对数: {len(deduped)}\n")
        f.write(f"# 来源: MUSE ({len(muse_pairs)}) + 人工种子 ({len(manual)})，去重后\n")
        f.write("# 格式: 英文词[TAB]中文词\n")
        f.write(f"#{'='*70}\n")
        for en, zh in deduped:
            f.write(f"{en}\t{zh}\n")

    print(f"\n{'='*60}")
    print(f"  ✅ 最终双语词典已生成: {FINAL_DICT}")
    print(f"    总词对数: {len(deduped)}")
    print(f"    ├─ MUSE 基础: {len(muse_pairs)}")
    print(f"    └─ 人工种子:  {len(manual)}（其中 {len(manual) - len(mused_zh)} 对新增）")
    print(f"\n    现在可以开始 Procrustes 对齐分析了。")


# ═══════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="BRI 跨语言对齐词典准备工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用流程:
  1. python prepare_bilingual_dict.py --step muse          # 下载 MUSE 词典
  2. python prepare_bilingual_dict.py --step cooccurrence  # 共现分析（需已有语料）
  3. 编辑 dicts/bri_seed_pairs_manual.txt                  # 填入翻译
  4. python prepare_bilingual_dict.py --step merge         # 合并词典
  5. 开始 Procrustes 对齐分析
        """,
    )
    parser.add_argument(
        "--step",
        choices=["all", "muse", "cooccurrence", "seed", "merge"],
        default="all",
        help="执行步骤（默认 all = 全部）",
    )
    args = parser.parse_args()

    if args.step in ("all", "muse"):
        print(f"\n{'='*60}")
        print("  第 1 步：下载 MUSE EN-ZH 词典")
        print(f"{'='*60}")
        download_muse_dict()

    if args.step in ("all", "cooccurrence"):
        print(f"\n{'='*60}")
        print("  第 2 步：共现分析 → 候选词")
        print(f"{'='*60}")
        run_cooccurrence_analysis()

    if args.step in ("all", "seed"):
        print(f"\n{'='*60}")
        print("  第 3 步：创建人工种子词对模板")
        print(f"{'='*60}")
        create_manual_seed_template()

    if args.step in ("all", "merge"):
        print(f"\n{'='*60}")
        print("  第 4 步：合并词典")
        print(f"{'='*60}")
        merge_dicts()

    if args.step == "all":
        print(f"\n{'='*60}")
        print(f"  ✅ 全部完成！")
        print(f"  最终词典: {FINAL_DICT}")
        print(f"  下一步: 运行分析管线分析")
        print(f"{'='*60}")


# ── 让脚本可以确保 json 模块可用 ────────────────────
import json


if __name__ == "__main__":
    main()
