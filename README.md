# From Debt Trap to Global Cooperation?

**A Diachronic Word Embedding Analysis of the Belt and Road Initiative in Western Mainstream Media (2013–2024)**

This repository contains the data, code, and analysis pipeline for a study tracing the semantic evolution of the Belt and Road Initiative (BRI) in three major Western English-language news outlets—The Guardian, BBC News, and The New York Times—from 2013 to 2024.

## Repository Structure

```
├── analyze.py                  # Main analysis pipeline
├── main.py                     # Corpus collection coordinator
├── config.py                   # API keys and configuration
├── utils.py                    # Shared utility functions
├── guardian_scraper.py         # Guardian API article retrieval
├── bbc_scraper.py              # BBC News article retrieval
├── nyt_scraper.py              # NYT API article retrieval
├── concordance.py              # Qualitative concordance extraction
├── requirements.txt            # Python dependencies
├── results/
│   ├── models/                 # Trained Word2Vec models
│   ├── metrics/                # Analysis output files (JSON)
│   ├── figures/                # Visualization output (PNG)
│   └── analysis_report.txt     # Summary report
├── corpus_output/              # Collected article corpus (JSONL)
└── paper_complete.md           # Full manuscript
```

## Key Findings

Using 994 articles across 10 sliding windows (3-year window, 1-year step), the study projects "BRI" onto five semantic axes:

| Axis | Trend | Kendall's τ |
|------|-------|-------------|
| Cooperation–Conflict | Positive shift | +0.956 |
| Multilateral–Unilateral | Positive shift | +0.719 |
| Openness–Closedness | Positive shift (U-shaped) | +0.629 |
| Development–Debt | Positive shift (non-linear) | +0.539 |
| Win-Win vs. Zero-Sum | No trend, consistently negative | −0.315 |

The central finding: China's core "win-win" framing has not been semantically integrated into Western media discourse.

## Requirements

Python 3.10+ with packages in `requirements.txt`.

## Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. API Keys

- **Guardian API**: Register at https://open-platform.theguardian.com/
- **NYT API**: Register at https://developer.nytimes.com/

Add your keys to `config.py`.

### 3. Replicate the Analysis

```bash
# Train Word2Vec models
python3 analyze.py --step train

# Run neighbor evolution analysis
python3 analyze.py --step neighbors-evolve

# Generate figures
python3 analyze.py --step visualize

# Generate summary report
python3 analyze.py --step report
```

### 4. Corpus Collection

```bash
python3 main.py --sources guardian
python3 main.py --sources bbc
python3 main.py --sources nyt
```

## Methodology Highlights

- **Centroid-based semantic axis projection**: Uses mean anchor word vectors for robustness
- **Bootstrap stability assessment**: 50 iterations per window quantify neighbor reliability
- **Anchor sensitivity analysis**: Leave-one-out testing confirms robustness
- **Cross-configuration testing**: Alternative parameters validate main trends

## Data Availability

Full article text cannot be shared due to copyright restrictions. Article URL lists and retrieval queries enable corpus reconstruction via the Guardian API, NYT API, and BBC News archives.

## Citation

[To be added upon publication]
