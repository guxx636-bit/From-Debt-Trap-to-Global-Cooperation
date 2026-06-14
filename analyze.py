#!/usr/bin/env python3
from __future__ import annotations
"""
BRI 语义漂移分析管线
=====================
核心研究问题："一带一路"在中外媒体话语空间中的向量偏移。

分析流程：
  0. 滑动窗口切分语料（2013-2024，3年窗口/1年步长）
  1. 每个窗口 × 每个语料 → Word2Vec 训练
  2. 中文 ↔ 英文：Procrustes 正交对齐
  3. 英文内部（西方 vs 东南亚）：直接比较
  4. 邻居集分析（重叠率、排序变化）
  5. 语义轴投影（合作-冲突、发展-债务等）
  6. 时间序列追踪（漂移轨迹）
  7. 可视化输出

用法：
    # 完整管线
    python3 analyze.py

    # 只训练（语料更新后）
    python3 analyze.py --skip-training

    # 只出图
    python3 analyze.py --skip-training --skip-alignment --step visualize

依赖：
    pip install gensim numpy matplotlib scikit-learn jieba
"""

import argparse
import json
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

# ── 第三方导入（友好报错） ──────────────────────────
try:
    from gensim.models import Word2Vec
    from gensim.models.callbacks import CallbackAny2Vec
except ImportError:
    Word2Vec = None
    CallbackAny2Vec = object  # 占位符，避免 NameError

try:
    from sklearn.preprocessing import normalize
except ImportError:
    normalize = None

try:
    from scipy.stats import kendalltau
except ImportError:
    kendalltau = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
except ImportError:
    plt = None

try:
    import jieba
except ImportError:
    jieba = None


# ═══════════════════════════════════════════════════════
#  配置
# ═══════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).parent
CORPUS_DIR   = PROJECT_ROOT / "corpus_output"
DICT_DIR     = PROJECT_ROOT / "dicts"
RESULTS_DIR  = PROJECT_ROOT / "results"
MODELS_DIR   = RESULTS_DIR / "models"
ALIGN_DIR    = RESULTS_DIR / "alignments"
METRICS_DIR  = RESULTS_DIR / "metrics"
FIGS_DIR     = RESULTS_DIR / "figures"
for d in [RESULTS_DIR, MODELS_DIR, ALIGN_DIR, METRICS_DIR, FIGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── 滑动窗口 ────────────────────────────────────────
WINDOW_SIZE = 3    # 年
WINDOW_STEP = 1    # 步长（年）
YEAR_START  = 2013
YEAR_END    = 2024

# Word2Vec 参数
W2V_PARAMS = dict(
    vector_size=300,
    window=10,
    min_count=5,
    workers=4,
    sg=1,                # skip-gram（对语义更敏感）
    epochs=20,
    negative=15,
    sample=1e-5,
)

# ── 目标词 ──────────────────────────────────────────
TARGET_CN = "一带一路"
TARGET_EN = "bri"  # 邻居分析用（单 token 缩写）

# ── 邻居分析 ────────────────────────────────────────
NEIGHBOR_K = 20       # top-K 邻居

# ── 语义轴（中英文独立定义）────────────────────────
# 格式: {轴名: (正极词列表, 负极词列表)}
SEMANTIC_AXES_CN = {
    "合作-冲突": (
        ["合作", "共赢", "互利", "伙伴", "对话", "协作", "团结"],
        ["冲突", "对抗", "竞争", "摩擦", "争端", "博弈", "遏制"],
    ),
    "发展-债务": (
        ["发展", "增长", "繁荣", "进步", "振兴", "现代化", "建设"],
        ["债务", "陷阱", "风险", "危机", "泡沫", "负担", "赤字"],
    ),
    "开放-封闭": (
        ["开放", "联通", "畅通", "自由", "贸易", "投资", "交流"],
        ["封闭", "脱钩", "保护主义", "壁垒", "制裁", "断链", "封锁"],
    ),
    "共赢-零和": (
        ["共赢", "双赢", "多赢", "共享", "普惠", "包容", "平等"],
        ["零和", "霸权", "扩张", "殖民", "剥削", "支配", "控制"],
    ),
    "多边-单边": (
        ["多边", "全球", "国际", "联合国", "治理", "体系", "秩序"],
        ["单边", "霸权", "独断", "排他", "冷战", "阵营", "分裂"],
    ),
}

SEMANTIC_AXES_EN = {
    "Cooperation-Conflict": (
        ["cooperation", "win-win", "partnership", "dialogue", "collaboration",
         "mutual", "cooperative"],
        ["conflict", "confrontation", "rivalry", "friction", "dispute",
         "competition", "containment"],
    ),
    "Development-Debt": (
        ["development", "growth", "prosperity", "progress", "modernization",
         "infrastructure", "connectivity"],
        ["debt", "trap", "risk", "crisis", "burden", "default", "unsustainable"],
    ),
    "Openness-Closedness": (
        ["open", "connectivity", "free", "trade", "investment", "integration",
         "exchange"],
        ["closed", "decoupling", "protectionism", "barrier", "sanctions",
         "blockade", "containment"],
    ),
    "Win-Win_vs_Zero-Sum": (
        ["win-win", "mutual", "shared", "inclusive", "equal", "partnership",
         "common"],
        ["zero-sum", "hegemony", "expansion", "dominance", "exploitation",
         "control", "coercion"],
    ),
    "Multilateral-Unilateral": (
        ["multilateral", "global", "international", "governance", "rules-based",
         "order", "institution"],
        ["unilateral", "hegemony", "exceptionalism", "cold war", "bloc",
         "division", "containment"],
    ),
}


# ═══════════════════════════════════════════════════════
#  第 0 步：滑动窗口切分
# ═══════════════════════════════════════════════════════

def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sliding_windows() -> list[tuple[str, int, int]]:
    """
    生成滑动窗口列表。

    返回: [(label, start_year, end_year), ...]
    例如: ("2013-2015", 2013, 2015), ("2014-2016", 2014, 2016), ...
    """
    windows = []
    y = YEAR_START
    while y + WINDOW_SIZE - 1 <= YEAR_END:
        label = f"{y}-{y + WINDOW_SIZE - 1}"
        windows.append((label, y, y + WINDOW_SIZE - 1))
        y += WINDOW_STEP
    return windows


def filter_by_year(articles: list[dict], year_start: int, year_end: int) -> list[dict]:
    """按年份范围过滤文章。"""
    filtered = []
    for art in articles:
        date_str = art.get("date", "")
        if not date_str or date_str == "unknown":
            continue
        try:
            year = int(date_str[:4])
            if year_start <= year <= year_end:
                filtered.append(art)
        except (ValueError, IndexError):
            continue
    return filtered


def corpus_stats():
    """打印语料概况。"""
    print(f"\n{'='*60}")
    print("  Corpus Overview")
    print(f"{'='*60}")

    for name, path in [
        ("Chinese", CORPUS_DIR / "corpus_cn.jsonl"),
        ("English (Western)", CORPUS_DIR / "corpus_en_west.jsonl"),
    ]:
        articles = _load_jsonl(path)
        years = Counter()
        for art in articles:
            d = art.get("date", "")
            if d and d != "unknown":
                years[d[:4]] += 1
        print(f"  {name}: {len(articles)} 篇")
        if years:
            print(f"    Year range: {min(years.keys())}–{max(years.keys())}, "
                  f"{len(years)} years")
            print(f"    Peak: {years.most_common(3)}")


# ═══════════════════════════════════════════════════════
#  第 1 步：Word2Vec 训练
# ═══════════════════════════════════════════════════════

def tokenize_cn(text: str) -> list[str]:
    """中文分词。"""
    if jieba is None:
        print("  ❌ jieba 未安装，无法处理中文")
        return []
    custom = ["一带一路", "共商共建共享", "人类命运共同体", "丝绸之路",
              "百年未有之大变局", "互联互通", "南南合作", "全球治理",
              "新型国际关系", "高质量发展", "双循环", "共同富裕",
              "中国式现代化", "数字丝绸之路", "健康丝绸之路",
              "绿色丝绸之路", "冰上丝绸之路", "空中丝绸之路"]
    for w in custom:
        jieba.add_word(w)
    return list(jieba.cut(text))


def tokenize_en(text: str) -> list[str]:
    """英文分词。"""
    text = text.lower()
    text = re.sub(r"[^\w\s\-']", " ", text)
    return [t for t in text.split() if len(t) >= 2]


class TrainingCallback(CallbackAny2Vec):
    def __init__(self, label: str):
        self.label = label
        self.epoch = 0

    def on_epoch_end(self, model):
        self.epoch += 1
        if self.epoch % 5 == 0:
            print(f"    epoch {self.epoch}/{W2V_PARAMS['epochs']} …", end="\r")


def prepare_corpus_sentences(
    articles: list[dict],
    tokenize_fn,
    lang: str,
) -> list[list[str]]:
    """将文章列表转为分词语句列表。"""
    sentences = []
    for art in articles:
        text = art.get("text", "")
        if not text:
            continue
        tokens = tokenize_fn(text)
        if len(tokens) >= 10:  # 过滤过短的句子
            sentences.append(tokens)
    return sentences


def train_w2v(
    sentences: list[list[str]],
    label: str,
    lang: str,
    force: bool = False,
) -> Path:
    """
    训练 Word2Vec 模型。

    参数
    -----
    sentences : list[list[str]]  分词语句列表
    label : str                  模型标签（如 "cn_2013-2015"）
    lang : str                   "cn" 或 "en"
    force : bool                 强制重新训练

    返回
    -----
    Path  模型文件路径
    """
    model_path = MODELS_DIR / f"{label}.model"

    if model_path.exists() and not force:
        return model_path

    if not sentences or len(sentences) < 10:
        print(f"  ⚠️ {label}: 语料不足（{len(sentences)} 句），跳过训练")
        return model_path

    print(f"  🏋️ 训练 {label}  …  {len(sentences)} 句, "
          f"{sum(len(s) for s in sentences)} 词")

    callback = TrainingCallback(label)
    model = Word2Vec(
        sentences=sentences,
        **W2V_PARAMS,
        callbacks=[callback],
    )
    model.save(str(model_path))
    print(f"    ✅ 已保存: {model_path}")
    return model_path


def load_w2v(path: Path) -> Word2Vec | None:
    """加载训练好的 Word2Vec 模型。"""
    if not path.exists():
        return None
    try:
        return Word2Vec.load(str(path))
    except Exception as e:
        print(f"  ❌ 加载模型失败 {path}: {e}")
        return None


def train_all(force: bool = False):
    """对每个窗口 × 每个语料训练 Word2Vec。"""
    windows = sliding_windows()
    print(f"\n{'='*60}")
    print(f"  Word2Vec 训练（{len(windows)} 个窗口）")
    print(f"{'='*60}")

    corpora = [
        ("cn", "corpus_cn.jsonl", tokenize_cn),
        ("en_west", "corpus_en_west.jsonl", tokenize_en),
    ]

    stats = {}
    for label, filename, tokenize_fn in corpora:
        all_articles = _load_jsonl(CORPUS_DIR / filename)
        print(f"\n  {label}: {len(all_articles)} 篇")
        stats[label] = {"total_articles": len(all_articles), "windows": {}}

        for win_label, y_start, y_end in windows:
            filtered = filter_by_year(all_articles, y_start, y_end)
            sentences = prepare_corpus_sentences(filtered, tokenize_fn, label)
            model_label = f"{label}_{win_label}"
            train_w2v(sentences, model_label, label, force)
            stats[label]["windows"][win_label] = {
                "articles": len(filtered),
                "sentences": len(sentences),
            }

    # 保存训练统计
    with open(METRICS_DIR / "training_stats.json", "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ 训练统计已保存: {METRICS_DIR / 'training_stats.json'}")


# ═══════════════════════════════════════════════════════
#  第 2 步：Procrustes 对齐
# ═══════════════════════════════════════════════════════

def load_bilingual_dict() -> dict[str, str]:
    """加载双语词典，返回 {英文词: 中文词} 映射。"""
    dict_path = DICT_DIR / "bilingual_dictionary.txt"
    if not dict_path.exists():
        dict_path = DICT_DIR / "muse_en_zh.txt"
    if not dict_path.exists():
        print(f"  ❌ 未找到双语词典")
        return {}

    pairs = {}
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                en = parts[0].strip().lower()
                zh = parts[1].strip()
                if en and zh:
                    pairs[en] = zh
    return pairs


def procrustes_align(
    model_cn: Word2Vec,
    model_en: Word2Vec,
    bilingual_dict: dict[str, str],
) -> tuple[np.ndarray, list[str]]:
    """
    Procrustes 正交对齐：将中文词向量空间旋转到英文空间。

    算法：
    1. 从双语词典中找到在两个模型中均存在的词对
    2. 构建源矩阵 X（英文词向量）和目标矩阵 Y（中文词向量）
    3. SVD: U, _, Vt = np.linalg.svd(Y^T X)
    4. 旋转矩阵 R = U V^T
    5. 中文新向量 = 中文原向量 · R

    参数
    -----
    model_cn : Word2Vec       中文模型
    model_en : Word2Vec       英文模型
    bilingual_dict : dict      双语词典 {英文词: 中文词}

    返回
    -----
    (R, seed_words)
        R : np.ndarray        正交旋转矩阵 (d x d)
        seed_words : list      实际使用的种子词对
    """
    # 找到在两个模型中均存在的种子词对
    seed_pairs = []
    for en_word, zh_word in bilingual_dict.items():
        if en_word in model_en.wv and zh_word in model_cn.wv:
            seed_pairs.append((en_word, zh_word))

    if len(seed_pairs) < 10:
        print(f"  ❌ 种子词对不足（{len(seed_pairs)}），无法对齐")
        return None, []

    dim = model_cn.wv.vector_size

    # 构造矩阵
    X = np.zeros((len(seed_pairs), dim))  # 英文向量
    Y = np.zeros((len(seed_pairs), dim))  # 中文向量
    for i, (en, zh) in enumerate(seed_pairs):
        X[i] = model_en.wv[en]
        Y[i] = model_cn.wv[zh]

    # 中心化
    X = normalize(X, axis=1)
    Y = normalize(Y, axis=1)

    # SVD ∘ Procrustes
    U, _, Vt = np.linalg.svd(Y.T @ X, full_matrices=False)

    # 确保是正交（反射修正）
    R = U @ Vt

    # 计算对齐质量
    Y_aligned = Y @ R
    sims = np.sum(Y_aligned * X, axis=1)
    print(f"  ℹ️ 对齐种子: {len(seed_pairs)} 对, "
          f"平均余弦相似度: {np.mean(sims):.4f}, "
          f"top-5 精度: {np.mean(sims > np.percentile(sims, 90)):.2%}")

    return R, [p[0] for p in seed_pairs]


def run_alignment(force: bool = False):
    """对所有窗口运行 Procrustes 对齐。"""
    windows = sliding_windows()
    bilingual_dict = load_bilingual_dict()
    if not bilingual_dict:
        print("  ❌ 双语词典加载失败")
        return

    print(f"\n{'='*60}")
    print(f"  Procrustes 对齐（{len(windows)} 个窗口）")
    print(f"{'='*60}")
    print(f"  双语词典: {len(bilingual_dict)} 对")

    results = {}
    for win_label, _, _ in windows:
        cn_path = MODELS_DIR / f"cn_{win_label}.model"
        en_path = MODELS_DIR / f"en_west_{win_label}.model"

        model_cn = load_w2v(cn_path)
        model_en = load_w2v(en_path)

        if model_cn is None or model_en is None:
            print(f"  ⚠️ {win_label}: 模型缺失，跳过对齐")
            continue

        align_path = ALIGN_DIR / f"procrustes_{win_label}.npy"
        if align_path.exists() and not force:
            print(f"  ℹ️ {win_label}: 对齐已存在，跳过")
            continue

        print(f"\n  {win_label}:")
        R, seeds = procrustes_align(model_cn, model_en, bilingual_dict)
        if R is not None:
            np.save(str(align_path), R)
            results[win_label] = {
                "seed_pairs": len(seeds),
                "rot_matrix": str(align_path),
            }

    if results:
        with open(METRICS_DIR / "alignment_results.json", "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n  ✅ 对齐结果已保存")


# ═══════════════════════════════════════════════════════
#  第 3 步：邻居分析
# ═══════════════════════════════════════════════════════

def get_aligned_vector(model_cn: Word2Vec, word: str, R: np.ndarray) -> np.ndarray | None:
    """获取中文词在英文空间中的对齐向量。"""
    if word not in model_cn.wv:
        return None
    v = model_cn.wv[word]
    if R is not None:
        v = v @ R
    return v / (np.linalg.norm(v) + 1e-10)


def nearest_neighbors_dense(
    query_vec: np.ndarray,
    model: Word2Vec,
    k: int = NEIGHBOR_K,
    exclude: set = None,
) -> list[tuple[str, float]]:
    """
    在模型中找与 query_vec 最近的 k 个词。

    （不使用 model.wv.most_similar，因为 query_vec 可能来自
     对齐后的向量，不在原始词汇表中。）
    """
    if exclude is None:
        exclude = set()
    norms = np.linalg.norm(model.wv.vectors, axis=1)
    sims = model.wv.vectors @ query_vec / (norms * np.linalg.norm(query_vec) + 1e-10)

    # 获取 top-k 索引（排除查询词本身）
    top_indices = np.argsort(sims)[::-1]
    results = []
    for idx in top_indices:
        word = model.wv.index_to_key[idx]
        if word in exclude:
            continue
        results.append((word, float(sims[idx])))
        if len(results) >= k:
            break
    return results


def neighbor_similarity(
    model_a: Word2Vec,
    model_b: Word2Vec,
    word_a: str,
    word_b: str,
    R: np.ndarray | None,
    k: int = NEIGHBOR_K,
) -> dict:
    """
    跨语言邻居集分析。

    将 word_a（中文"一带一路"）通过 Procrustes 映射到英文空间，
    与 word_b（英文"belt and road"）的邻居集做比较。

    返回:
    {
        "cn_neighbors": [word, ...],
        "en_neighbors": [word, ...],
        "overlap": [...],         # 共有邻居
        "overlap_rate": float,    # Jaccard 相似度
        "rank_change": {...},     # 排序变化
    }
    """
    # 中文→英文空间的对齐向量
    v_cn_aligned = get_aligned_vector(model_a, word_a, R)
    if v_cn_aligned is None:
        return {}

    # 英文向量
    if word_b not in model_b.wv:
        return {}
    v_en = model_b.wv[word_b]
    v_en = v_en / (np.linalg.norm(v_en) + 1e-10)

    # 邻居
    cn_nb = nearest_neighbors_dense(v_cn_aligned, model_b, k,
                                     exclude={word_a, word_b})
    en_nb = nearest_neighbors_dense(v_en, model_b, k,
                                     exclude={word_a, word_b})

    cn_words = [w for w, _ in cn_nb]
    en_words = [w for w, _ in en_nb]

    # 重叠
    cn_set, en_set = set(cn_words), set(en_words)
    overlap = list(cn_set & en_set)
    overlap_rate = len(overlap) / len(cn_set | en_set) if cn_set | en_set else 0

    # 排序变化
    rank_change = {}
    for w in overlap:
        r_cn = cn_words.index(w)
        r_en = en_words.index(w)
        rank_change[w] = {"cn_rank": r_cn + 1, "en_rank": r_en + 1,
                          "diff": r_cn - r_en}

    return {
        "cn_source": word_a,
        "en_source": word_b,
        "cn_neighbors": cn_words,
        "en_neighbors": en_words,
        "overlap": overlap,
        "overlap_rate": round(overlap_rate, 4),
        "rank_changes": rank_change,
    }


def neighbor_similarity_en(
    model_a: Word2Vec,
    model_b: Word2Vec,
    word: str = TARGET_EN,
    k: int = NEIGHBOR_K,
) -> dict:
    """
    英文内部邻居集对比（西方 vs 东南亚）。
    不需要对齐，直接比较。
    """
    if word not in model_a.wv or word not in model_b.wv:
        return {}

    v_a = model_a.wv[word]
    v_b = model_b.wv[word]

    nb_a = nearest_neighbors_dense(v_a, model_a, k, exclude={word})
    nb_b = nearest_neighbors_dense(v_b, model_b, k, exclude={word})

    words_a = [w for w, _ in nb_a]
    words_b = [w for w, _ in nb_b]

    set_a, set_b = set(words_a), set(words_b)
    overlap = list(set_a & set_b)
    overlap_rate = len(overlap) / len(set_a | set_b) if set_a | set_b else 0

    return {
        "source_word": word,
        "model_a_neighbors": words_a,
        "model_b_neighbors": words_b,
        "overlap": overlap,
        "overlap_rate": round(overlap_rate, 4),
    }


def run_neighbor_analysis():
    """对所有窗口 × 对比层进行邻居分析。"""
    windows = sliding_windows()
    bilingual_dict = load_bilingual_dict()

    print(f"\n{'='*60}")
    print(f"  邻居集分析（{len(windows)} 个窗口）")
    print(f"{'='*60}")

    # ── 对比层 1：中文 vs 西方英文（跨语言） ──
    cn_vs_en = []
    for win_label, _, _ in windows:
        cn_path = MODELS_DIR / f"cn_{win_label}.model"
        en_path = MODELS_DIR / f"en_west_{win_label}.model"
        align_path = ALIGN_DIR / f"procrustes_{win_label}.npy"

        model_cn = load_w2v(cn_path)
        model_en = load_w2v(en_path)
        if model_cn is None or model_en is None:
            continue

        R = np.load(align_path) if align_path.exists() else None
        if R is None:
            continue

        result = neighbor_similarity(model_cn, model_en,
                                      TARGET_CN, TARGET_EN, R)
        if result:
            result["window"] = win_label
            result["comparison"] = "cn_vs_en_west"
            cn_vs_en.append(result)
            print(f"  {win_label}  CN→EN: 邻居重叠率 = {result['overlap_rate']:.2%}")

    # ── 保存 ──
    all_results = {"cn_vs_en_west": cn_vs_en}
    out_path = METRICS_DIR / "neighbor_analysis.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ 邻居分析已保存: {out_path}")


# ═══════════════════════════════════════════════════════
#  第 4 步：语义轴投影
# ═══════════════════════════════════════════════════════

def project_on_axis(
    model: Word2Vec,
    target_word: str,
    pos_words: list[str],
    neg_words: list[str],
) -> float:
    """
    将目标词投影到语义轴上（使用质心法）。

    先计算正极和负极锚词的质心向量（平均向量），
    然后计算目标词与两个质心的余弦相似度之差。

    位置 = sim(target, centroid_pos) - sim(target, centroid_neg)

    正值 → 靠近正极；负值 → 靠近负极。
    质心法比锚词平均相似度法对内部不一致更鲁棒。
    """
    if target_word not in model.wv:
        return None

    target_vec = model.wv[target_word]
    target_norm = target_vec / (np.linalg.norm(target_vec) + 1e-10)

    # 计算正极质心
    pos_vecs = [model.wv[w] for w in pos_words if w in model.wv]
    neg_vecs = [model.wv[w] for w in neg_words if w in model.wv]

    if not pos_vecs and not neg_vecs:
        return None

    # 质心 = 平均向量
    if pos_vecs:
        centroid_pos = np.mean(pos_vecs, axis=0)
        centroid_pos = centroid_pos / (np.linalg.norm(centroid_pos) + 1e-10)
        pos_sim = float(centroid_pos @ target_norm)
    else:
        pos_sim = 0.0

    if neg_vecs:
        centroid_neg = np.mean(neg_vecs, axis=0)
        centroid_neg = centroid_neg / (np.linalg.norm(centroid_neg) + 1e-10)
        neg_sim = float(centroid_neg @ target_norm)
    else:
        neg_sim = 0.0
    return float(pos_sim - neg_sim)


def run_semantic_axes():
    """对所有窗口 × 语言 × 语义轴做投影分析。"""
    windows = sliding_windows()
    bilingual_dict = load_bilingual_dict()

    print(f"\n{'='*60}")
    print(f"  语义轴投影分析")
    print(f"{'='*60}")

    corpora_config = [
        ("cn", "cn", SEMANTIC_AXES_CN, "corpus_cn.jsonl"),
        ("en_west", "en", SEMANTIC_AXES_EN, "corpus_en_west.jsonl"),
    ]

    all_proj = defaultdict(lambda: defaultdict(dict))

    for corpus_key, lang, axes, _ in corpora_config:
        for win_label, _, _ in windows:
            model_path = MODELS_DIR / f"{corpus_key}_{win_label}.model"
            model = load_w2v(model_path)
            if model is None:
                continue

            target = TARGET_CN if lang == "cn" else TARGET_EN

            for axis_name, (pos_words, neg_words) in axes.items():
                score = project_on_axis(model, target, pos_words, neg_words)
                if score is not None:
                    all_proj[corpus_key][win_label][axis_name] = round(score, 4)

    # ── 保存 ──
    out_path = METRICS_DIR / "semantic_axes.json"
    with open(out_path, "w") as f:
        json.dump(all_proj, f, ensure_ascii=False, indent=2)
    print(f"  ✅ 语义轴投影已保存: {out_path}")

    # 打印摘要
    for corpus in ["cn", "en_west"]:
        if corpus not in all_proj:
            continue
        print(f"\n  【{corpus}】")
        for win_label in sorted(all_proj[corpus].keys()):
            axes_scores = all_proj[corpus][win_label]
            scores_str = " | ".join(
                f"{k}: {v:+.3f}" for k, v in list(axes_scores.items())[:3]
            )
            print(f"    {win_label}:  {scores_str}")


# ═══════════════════════════════════════════════════════
#  第 5 步：BRI 邻居词演变
# ═══════════════════════════════════════════════════════

NEIGHBOR_EVOLVE_K = 15  # 每个窗口取 top-15 邻居


def run_neighbor_evolution():
    """
    对 en_west 语料，输出每个窗口中 'bri' 的 top-N 邻居词。

    这能直接看到 BRI 在英美媒体语境中的语义上下文如何随时间变化。
    """
    windows = sliding_windows()
    print(f"\n{'='*60}")
    print(f"  BRI 邻居词演变（en_west, top-{NEIGHBOR_EVOLVE_K}）")
    print(f"{'='*60}")

    all_data = {}
    for win_label, _, _ in windows:
        model_path = MODELS_DIR / f"en_west_{win_label}.model"
        model = load_w2v(model_path)
        if model is None:
            continue

        if TARGET_EN not in model.wv:
            print(f"  {win_label}: 'bri' 不在词表中，跳过")
            continue

        neighbors = model.wv.most_similar(TARGET_EN, topn=NEIGHBOR_EVOLVE_K)
        neighbor_words = [(w, round(s, 4)) for w, s in neighbors]
        all_data[win_label] = neighbor_words

        # 打印
        top5 = ", ".join(f"{w}({s:.3f})" for w, s in neighbor_words[:5])
        print(f"  {win_label}:  {top5}")

    if not all_data:
        print("  ⚠️ 未找到邻居数据")
        return

    # 保存 JSON
    out_path = METRICS_DIR / "neighbor_evolution.json"
    with open(out_path, "w") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ 邻居演变数据已保存: {out_path}")

    return all_data


def _plot_neighbor_evolution():
    """BRI 邻居词演变热图。"""
    data = _load_json_metrics("neighbor_evolution.json")
    if not data:
        return

    windows = sorted(data.keys())

    # 收集所有出现过的邻居词（按总频率）
    word_freq: Counter = Counter()
    for win, nb in data.items():
        for w, _ in nb:
            word_freq[w] += 1
    # 取出现最频繁的 20 个词做热图
    top_words = [w for w, _ in word_freq.most_common(20)]

    # 构建矩阵：词 × 窗口，值为相似度
    matrix = np.full((len(top_words), len(windows)), np.nan)
    for j, win in enumerate(windows):
        nb_dict = dict(data[win])
        for i, word in enumerate(top_words):
            if word in nb_dict:
                matrix[i, j] = nb_dict[word]

    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=0.6)

    # 标注
    ax.set_xticks(range(len(windows)))
    ax.set_xticklabels(windows, rotation=45, ha="right")
    ax.set_yticks(range(len(top_words)))
    ax.set_yticklabels(top_words)
    ax.set_title("BRI Neighbor Words Across Time (Western English Media)")

    # 在格子里标注相似度值
    for i in range(len(top_words)):
        for j in range(len(windows)):
            val = matrix[i, j]
            if not np.isnan(val):
                color = "white" if val > 0.35 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color=color)

    plt.colorbar(im, label="Cosine Similarity to 'bri'")
    plt.tight_layout()
    fig.savefig(FIGS_DIR / "neighbor_evolution_heatmap.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Neighbor evolution heatmap saved")


# ═══════════════════════════════════════════════════════
#  第 6 步：关键事件锚定
# ═══════════════════════════════════════════════════════

# BRI 话语关键事件（用于趋势图标注）
KEY_EVENTS = {
    "2017.5": "1st BRI Forum",
    "2019.4": "2nd BRI Forum",
    "2020.1": "COVID-19",
    "2021.6": "Debt-trap discourse peak",
    "2023.10": "3rd BRI Forum",
}


# ═══════════════════════════════════════════════════════
#  第 7 步：统计检验 (Mann-Kendall)
# ═══════════════════════════════════════════════════════

def run_statistical_tests():
    """
    对每个语料 × 每条语义轴跑 Mann-Kendall 趋势检验。

    检验每条语义轴投影值的时间序列是否存在显著的单调趋势。
    输出 Kendall's tau 和 p-value。
    """
    if kendalltau is None:
        print("  ❌ scipy.stats.kendalltau 不可用，请安装 scipy")
        return

    data = _load_json_metrics("semantic_axes.json")
    if not data:
        print("  ⚠️ 请先运行 --step axes")
        return

    print(f"\n{'='*60}")
    print(f"  Mann-Kendall 趋势检验")
    print(f"{'='*60}")

    results = {}
    for corpus_key in ["cn", "en_west"]:
        if corpus_key not in data:
            continue
        label = "Chinese" if corpus_key == "cn" else "English (Western)"
        print(f"\n  [{label}]")

        win_data = data[corpus_key]
        windows = sorted(win_data.keys())
        if len(windows) < 4:
            print(f"    ⚠️ 窗口数不足（{len(windows)}），无法检验")
            continue

        x = list(range(len(windows)))  # 时间索引
        axes = list(win_data[windows[0]].keys())
        corp_results = {}

        for axis in axes:
            y = [win_data[w].get(axis, 0) for w in windows]
            # 过滤掉极端值（早期中文窗口的 1.0/0.0）
            if all(abs(v) > 0.99 or abs(v) < 0.01 for v in y):
                corp_results[axis] = {"tau": "N/A", "p": "N/A", "note": "extreme values"}
                print(f"    {axis}: tau=N/A (extreme values)")
                continue

            tau, p = kendalltau(x, y)

            sig = ""
            if p < 0.001:
                sig = "***"
            elif p < 0.01:
                sig = "**"
            elif p < 0.05:
                sig = "*"
            direction = "↑" if tau > 0 else "↓"

            corp_results[axis] = {"tau": round(tau, 4), "p": round(p, 4)}
            print(f"    {axis}: tau={tau:+.4f}  p={p:.4f} {sig}  {direction}")

        results[corpus_key] = corp_results

    # 保存
    out_path = METRICS_DIR / "statistical_tests.json"
    with open(out_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ 统计检验已保存: {out_path}")


# ═══════════════════════════════════════════════════════
#  第 8 步："China" 参照词分析
# ═══════════════════════════════════════════════════════

REFERENCE_WORD = "china"


def run_reference_analysis():
    """
    用 "china" 作为参照词，跑同样的语义轴投影。

    如果 "bri" 的漂移方向与 "china" 一致，
    说明这是泛化的"中国相关话语"变化而非 BRI 特有。
    如果方向不同，则 BRI 的漂移是独特的发现。
    """
    windows = sliding_windows()
    print(f"\n{'='*60}")
    print(f"  参照词分析: '{REFERENCE_WORD}' vs '{TARGET_EN}'")
    print(f"{'='*60}")

    # 用 en_west 模型，同时跑 bri 和 china
    model_results = {}
    for win_label, _, _ in windows:
        model_path = MODELS_DIR / f"en_west_{win_label}.model"
        model = load_w2v(model_path)
        if model is None:
            continue

        for target in [TARGET_EN, REFERENCE_WORD]:
            if target not in model.wv:
                continue
            if target not in model_results:
                model_results[target] = {}

            scores = {}
            for axis_name, (pos_words, neg_words) in SEMANTIC_AXES_EN.items():
                score = project_on_axis(model, target, pos_words, neg_words)
                if score is not None:
                    scores[axis_name] = round(score, 4)

            model_results[target][win_label] = scores

    # 打印对比
    for target in [TARGET_EN, REFERENCE_WORD]:
        if target not in model_results:
            continue
        label = "BRI" if target == TARGET_EN else "China"
        print(f"\n  [{label}]")
        wins = sorted(model_results[target].keys())
        for w in wins:
            scores = model_results[target][w]
            top3 = " | ".join(
                f"{k}: {v:+.3f}" for k, v in list(scores.items())[:3]
            )
            print(f"    {w}:  {top3}")

    # 保存数据
    out_path = METRICS_DIR / "reference_analysis.json"
    with open(out_path, "w") as f:
        json.dump(model_results, f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ 参照词分析已保存: {out_path}")


def _plot_reference_comparison():
    """BRI vs China 语义轴对比图（特定窗口）。"""
    data = _load_json_metrics("reference_analysis.json")
    if not data:
        return

    windows = sliding_windows()
    if not windows:
        return

    # 取中点窗口 + 最后窗口
    mid_idx = len(windows) // 2
    target_wins = [windows[0][0], windows[mid_idx][0], windows[-1][0]]

    for axis_name in list(SEMANTIC_AXES_EN.keys())[:3]:  # 前 3 条轴
        fig, ax = plt.subplots(figsize=(8, 4))

        for target, color, marker, label in [
            (TARGET_EN, "#3498DB", "o", "BRI"),
            (REFERENCE_WORD, "#E74C3C", "s", "China"),
        ]:
            if target not in data:
                continue
            vals = []
            valid_wins = []
            for w in windows:
                wl = w[0]
                if wl in data[target] and axis_name in data[target][wl]:
                    vals.append(data[target][wl][axis_name])
                    valid_wins.append(wl)
            if vals:
                ax.plot(valid_wins, vals, marker=marker, color=color,
                        linewidth=2, label=label)

        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_title(f"'{axis_name}' - BRI vs China Comparison")
        ax.set_xlabel("Time Window")
        ax.set_ylabel("Axis Position")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        fig.savefig(FIGS_DIR / f"reference_{axis_name}.png", dpi=150,
                    bbox_inches="tight")
        plt.close(fig)

    print(f"  📊 Reference comparison plots saved")


# ═══════════════════════════════════════════════════════
#  第 9 步：稳健性测试
# ═══════════════════════════════════════════════════════

def run_robustness_test():
    """
    用不同的 Word2Vec 参数重新训练 en_west 模型，
    验证语义轴趋势是否稳健。

    使用: window=5（原 10）, vector_size=200（原 300）
    比较新旧结果的相关性。
    """
    if kendalltau is None:
        print("  ❌ scipy.stats.kendalltau 不可用")
        return

    print(f"\n{'='*60}")
    print(f"  稳健性测试：不同 Word2Vec 参数")
    print(f"{'='*60}")

    # 1. 用替代参数训练
    alt_params = W2V_PARAMS.copy()
    alt_params.update(window=5, vector_size=200, epochs=15)
    tag = "robust"

    en_articles = _load_jsonl(CORPUS_DIR / "corpus_en_west.jsonl")
    windows = sliding_windows()
    models_alt = {}

    print(f"\n  训练替代模型 (window=5, size=200) …")
    for win_label, y_start, y_end in windows:
        filtered = filter_by_year(en_articles, y_start, y_end)
        sentences = prepare_corpus_sentences(filtered, tokenize_en, "en")
        if len(sentences) < 10:
            continue

        model_label = f"en_west_{win_label}_{tag}"
        model_path = MODELS_DIR / f"{model_label}.model"
        if not model_path.exists():
            print(f"    {win_label} …")
            model = Word2Vec(sentences=sentences, **alt_params)
            model.save(str(model_path))
        else:
            model = load_w2v(model_path)
        models_alt[win_label] = model

    # 2. 跑语义轴
    print(f"\n  计算替代模型的语义轴投影 …")
    alt_results = {}
    for win_label, model in models_alt.items():
        if model is None:
            continue
        if TARGET_EN not in model.wv:
            continue
        scores = {}
        for axis_name, (pos, neg) in SEMANTIC_AXES_EN.items():
            s = project_on_axis(model, TARGET_EN, pos, neg)
            if s is not None:
                scores[axis_name] = round(s, 4)
        if scores:
            alt_results[win_label] = scores

    # 3. 加载原结果做对比
    orig_data = _load_json_metrics("semantic_axes.json")
    if "en_west" not in orig_data:
        print("  ⚠️ 请先运行 --step axes 获得基线结果")
        return

    # 4. 计算相关性
    print(f"\n  与原模型结果对比：")
    report_lines = ["Robustness Test Report", "=" * 50,
                    f"Alternative config: window={alt_params['window']}, "
                    f"vector_size={alt_params['vector_size']}",
                    f"Original config:   window={W2V_PARAMS['window']}, "
                    f"vector_size={W2V_PARAMS['vector_size']}", ""]

    axes_list = list(SEMANTIC_AXES_EN.keys())
    for axis in axes_list:
        orig_vals = []
        alt_vals = []
        shared_wins = []
        for wl in sorted(alt_results.keys()):
            if wl in orig_data.get("en_west", {}) and axis in orig_data["en_west"][wl]:
                ov = orig_data["en_west"][wl][axis]
                av = alt_results[wl].get(axis)
                if av is not None:
                    orig_vals.append(ov)
                    alt_vals.append(av)
                    shared_wins.append(wl)

        if len(orig_vals) >= 4:
            tau, p = kendalltau(orig_vals, alt_vals)
            report_lines.append(
                f"  {axis}: Kendall's τ = {tau:.4f}, p = {p:.4f}"
                f"  ({len(shared_wins)} windows)"
            )
            # 也输出方向一致性
            orig_trend = "↑" if orig_vals[-1] > orig_vals[0] else "↓"
            alt_trend = "↑" if alt_vals[-1] > alt_vals[0] else "↓"
            match = "✓" if orig_trend == alt_trend else "✗"
            report_lines.append(
                f"    Trend directions: orig {orig_trend}, alt {alt_trend} {match}"
            )
        else:
            report_lines.append(f"  {axis}: insufficient shared windows")

    # 完整输出
    report_path = RESULTS_DIR / "robustness_report.txt"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    print("\n".join(report_lines))
    print(f"\n  ✅ 稳健性报告已保存: {report_path}")


# ═══════════════════════════════════════════════════════
#  第 10 步：可视化
# ═══════════════════════════════════════════════════════

def visualize_all():
    """生成所有图表（仅英文西方语料，无中文/东南亚）。"""
    if plt is None:
        print("  ❌ matplotlib 未安装")
        return

    # ── 图 1：BRI 邻居词演变热图 ──
    _plot_neighbor_evolution()

    # ── 图 2：语义轴投影时间序列（仅 en_west） ──
    _plot_semantic_axes_timeseries()

    # ── 图 3：BRI vs China 参照对比 ──
    _plot_reference_comparison()

    print(f"\n  ✅ 所有图表已保存至: {FIGS_DIR}")


def _setup_chinese_font():
    """设置 matplotlib 中文字体（macOS / Linux 通用）。"""
    try:
        import matplotlib.font_manager as fm
        # 搜索系统已安装的中文字体
        cn_fonts = [f.name for f in fm.fontManager.ttflist
                     if any(k in f.name for k in ["PingFang", "Heiti", "STHeiti",
                                                   "Noto Sans CJK", "Noto Sans SC",
                                                   "WenQuanYi", "Microsoft YaHei",
                                                   "SimHei", "Source Han"])]
        if cn_fonts:
            plt.rcParams["font.sans-serif"] = cn_fonts + ["DejaVu Sans"]
        else:
            # fallback: 系统可能没有中文字体，用英文标签代替
            plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass


def _load_json_metrics(name: str) -> dict:
    path = METRICS_DIR / name
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _plot_neighbor_overlap():
    """Neighbor overlap rate time series."""
    data = _load_json_metrics("neighbor_analysis.json")
    if not data:
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    for comp_label, comp_data in data.items():
        if not comp_data:
            continue
        windows = [d["window"] for d in comp_data]
        rates = [d["overlap_rate"] * 100 for d in comp_data]

        label_map = {
            "cn_vs_en_west": "Chinese vs English (cross-lingual)",
        }
        ax.plot(windows, rates, marker="o", linewidth=2,
                label=label_map.get(comp_label, comp_label))

    ax.set_xlabel("Time Window")
    ax.set_ylabel("Neighbor Overlap Rate (%)")
    ax.set_title("BRI Neighbor Overlap Across Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig(FIGS_DIR / "neighbor_overlap_timeseries.png", dpi=150)
    plt.close(fig)
    print(f"  📊 Neighbor overlap plot saved")


def _plot_semantic_axes_timeseries():
    """Semantic axis projection time series (en_west only, single panel)."""
    data = _load_json_metrics("semantic_axes.json")
    if not data:
        return

    corpus_key = "en_west"
    if corpus_key not in data:
        print(f"  Skipping semantic axes plot: {corpus_key} not found")
        return

    win_data = data[corpus_key]
    windows = sorted(win_data.keys())
    if not windows:
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    all_axes = set()
    for w in windows:
        all_axes.update(win_data[w].keys())
    all_axes = sorted(all_axes)

    colors = plt.cm.Set1(np.linspace(0, 1, len(all_axes)))
    for axis_name, color in zip(all_axes, colors):
        values = [win_data[w].get(axis_name, 0) for w in windows]
        ax.plot(windows, values, marker="o", linewidth=2,
                label=axis_name, color=color)

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)

    for event_label, event_date_str in KEY_EVENTS.items():
        for w in windows:
            w_start = int(w.split("-")[0])
            w_end = int(w.split("-")[1])
            ev_year = float(event_label.split(".")[0])
            ev_month = float(event_label.split(".")[1]) / 12
            ev_decimal = ev_year + ev_month
            if w_start <= ev_decimal <= w_end:
                ax.axvline(x=w, color="gray", linestyle=":", alpha=0.5, linewidth=1)
                ax.text(w, ax.get_ylim()[1] * 0.95, event_date_str,
                        rotation=45, fontsize=7, ha="right", va="top", alpha=0.7)
                break

    ax.set_title("BRI Semantic Axis Projections — English (Western) Media")
    ax.set_xlabel("Time Window")
    ax.set_ylabel("Axis Position (positive = left pole)")
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig(FIGS_DIR / "semantic_axes_timeseries.png", dpi=150)
    plt.close(fig)
    print(f"  Semantic axes time series saved (en_west only)")


def _plot_neighbor_heatmap():
    """指定窗口下的邻居对比热图。"""
    data = _load_json_metrics("neighbor_analysis.json")
    if not data:
        return

    # 取中间一个窗口做示例
    comp = "cn_vs_en_west"
    if comp not in data or not data[comp]:
        return

    # 取中间窗口
    mid_idx = len(data[comp]) // 2
    entry = data[comp][mid_idx]
    win = entry.get("window", "unknown")
    overlap = entry.get("overlap", [])
    cn_nb = entry.get("cn_neighbors", [])
    en_nb = entry.get("en_neighbors", [])

    # 构建热图矩阵：共有邻居 × 两个排序
    if not overlap:
        return

    # 按英文排序排列
    overlap_sorted = sorted(overlap, key=lambda w: en_nb.index(w))
    matrix = np.zeros((len(overlap_sorted), 2))
    for i, w in enumerate(overlap_sorted):
        matrix[i, 0] = cn_nb.index(w) + 1  # 中文侧排名
        matrix[i, 1] = en_nb.index(w) + 1  # 英文侧排名

    fig, ax = plt.subplots(figsize=(6, max(4, len(overlap_sorted) * 0.4)))
    im = ax.imshow(matrix, cmap="YlOrRd_r", aspect="auto")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["CN→EN Rank", "EN Rank"])
    ax.set_yticks(range(len(overlap_sorted)))
    ax.set_yticklabels(overlap_sorted)
    ax.set_title(f"Shared Neighbor Rankings — {win}")

    # 在格子里标注数字
    for i in range(len(overlap_sorted)):
        for j in range(2):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                    fontsize=9, color="black" if matrix[i, j] > 10 else "white")

    plt.colorbar(im, label="Rank (lower = closer)")
    plt.tight_layout()
    fig.savefig(FIGS_DIR / f"neighbor_heatmap_{win}.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Neighbor heatmap saved ({win})")


def _plot_axis_radar():
    """语义轴雷达图（对比同一窗口下三个语料的位置）。"""
    data = _load_json_metrics("semantic_axes.json")
    if not data:
        return

    windows = sliding_windows()
    if not windows:
        return
    # 用中间窗口
    mid_idx = len(windows) // 2
    win_label = windows[mid_idx][0]

    corpora = ["cn", "en_west"]
    labels_map = {"cn": "Chinese", "en_west": "English (Western)"}

    # 收集该窗口下所有语料的轴数据
    axes_names = set()
    for c in corpora:
        if c in data and win_label in data[c]:
            axes_names.update(data[c][win_label].keys())
    axes_names = sorted(axes_names)

    if not axes_names:
        return

    num_axes = len(axes_names)
    angles = np.linspace(0, 2 * np.pi, num_axes, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    colors = ["#E74C3C", "#3498DB", "#2ECC71"]
    for idx, c in enumerate(corpora):
        if c not in data or win_label not in data[c]:
            continue
        values = [data[c][win_label].get(a, 0) for a in axes_names]
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=labels_map[c],
                color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axes_names, fontsize=10)
    ax.set_title(f"BRI Semantic Axes Comparison — {win_label}", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)

    plt.tight_layout()
    fig.savefig(FIGS_DIR / f"axis_radar_{win_label}.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 语义轴雷达图已生成 ({win_label})")


# ═══════════════════════════════════════════════════════
#  第 6 步：文本报告
# ═══════════════════════════════════════════════════════

def generate_report():
    """生成分析报告的文本摘要。"""
    print(f"\n{'='*60}")
    print("  分析报告摘要")
    print(f"{'='*60}")

    neighbor_data = _load_json_metrics("neighbor_analysis.json")
    axis_data = _load_json_metrics("semantic_axes.json")

    report_lines = [f"BRI 语义漂移分析报告", f"{'='*50}", ""]

    # 邻居重叠
    if neighbor_data:
        report_lines.append("【邻居重叠率】")
        for comp, comp_data in neighbor_data.items():
            if not comp_data:
                continue
            label = "Chinese → English"
            rates = [d["overlap_rate"] * 100 for d in comp_data]
            wins = [d["window"] for d in comp_data]
            report_lines.append(f"  {label}:")
            report_lines.append(f"    起始 {wins[0]}: {rates[0]:.1f}%")
            report_lines.append(f"    峰值: {max(rates):.1f}%")
            report_lines.append(f"    末值 {wins[-1]}: {rates[-1]:.1f}%")
            report_lines.append(f"    趋势: {'↑' if rates[-1] > rates[0] else '↓'} "
                                f"{abs(rates[-1] - rates[0]):.1f}%")
        report_lines.append("")

    # 语义轴
    if axis_data:
        report_lines.append("【语义轴投影】")
        windows = sliding_windows()
        first_win = windows[0][0]
        last_win = windows[-1][0]

        for corpus_key, corpus_label in [("cn", "Chinese"), ("en_west", "English (Western)")]:
            if corpus_key not in axis_data:
                continue
            report_lines.append(f"  {corpus_label}:")
            for axis_name in ["合作-冲突", "发展-债务", "Cooperation-Conflict",
                               "Development-Debt"]:
                # 跳过不存在的轴
                continue
            # 取实际存在的轴
            win0 = axis_data[corpus_key].get(first_win, {})
            win1 = axis_data[corpus_key].get(last_win, {})
            all_axes = set(list(win0.keys()) + list(win1.keys()))
            for ax in sorted(all_axes):
                v0 = win0.get(ax, "N/A")
                v1 = win1.get(ax, "N/A")
                report_lines.append(f"    {ax}:  {first_win}={v0}  →  {last_win}={v1}")
        report_lines.append("")

    report_path = RESULTS_DIR / "analysis_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"\n  📄 报告已保存: {report_path}")
    for line in report_lines:
        print(f"  {line}" if not line.startswith("【") else f"\n{line}")


# ═══════════════════════════════════════════════════════
#  主流程
# ═══════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="BRI 语义漂移分析管线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--skip-training", action="store_true",
                        help="跳过 Word2Vec 训练")
    parser.add_argument("--skip-alignment", action="store_true",
                        help="跳过 Procrustes 对齐")
    parser.add_argument("--force", action="store_true",
                        help="强制重新运行（覆盖已有结果）")
    parser.add_argument("--step", choices=["all", "train", "align",
                                            "neighbors", "neighbors-evolve",
                                            "axes", "stats", "reference",
                                            "robustness", "visualize", "report"],
                        default="all",
                        help="执行步骤")
    args = parser.parse_args()

    # 检查依赖
    if Word2Vec is None:
        print("❌ gensim 未安装，请运行: pip install gensim")
        sys.exit(1)

    # 语料概况
    corpus_stats()

    if args.step in ("all", "train") and not args.skip_training:
        train_all(force=args.force)

    if args.step in ("all", "align") and not args.skip_alignment:
        run_alignment(force=args.force)

    if args.step in ("all", "neighbors"):
        run_neighbor_analysis()

    if args.step in ("all", "axes"):
        run_semantic_axes()

    if args.step in ("all", "neighbors-evolve"):
        run_neighbor_evolution()

    if args.step in ("all", "stats"):
        run_statistical_tests()

    if args.step in ("all", "reference"):
        run_reference_analysis()

    if args.step in ("all", "robustness"):
        run_robustness_test()

    if args.step in ("all", "visualize"):
        visualize_all()

    if args.step in ("all", "report"):
        generate_report()

    if args.step == "all":
        print(f"\n{'='*60}")
        print(f"  ✅ 分析管线全部完成！")
        print(f"  结果目录: {RESULTS_DIR}")
        print(f"    ├── models/     Word2Vec 模型")
        print(f"    ├── alignments/ Procrustes 旋转矩阵")
        print(f"    ├── metrics/    量化分析结果 (JSON)")
        print(f"    ├── figures/    图表 (PNG)")
        print(f"    └── analysis_report.txt  报告摘要")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
