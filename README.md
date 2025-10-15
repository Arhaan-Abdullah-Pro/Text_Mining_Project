# Multilingual Review Analyzer (Improved Prototype)

This repository contains an improved, GitHub-ready version of a multilingual customer review analyzer.
It preserves the prototype architecture while improving language detection, sentiment heuristics, and topic extraction.

## Contents
- `analyze.py` - Main script (prototype). Generates sample data, analyzes language, sentiment, topics, and writes outputs to `./output/`.
- `requirements.txt` - Suggested Python dependencies.
- `.gitignore` - Common ignores for Python projects.
- `README.md` - This file.

## Quick start (local)
1. Create a virtual environment (recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # macOS/Linux
   .\.venv\Scripts\activate  # Windows (PowerShell/CMD)
   ```
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
   *Note*: transformers + torch are optional for heavy NLP tasks. The script works without them for the prototype but installing them enables production-grade replacements.
3. Run the analyzer:
   ```bash
   python analyze.py
   ```
4. Outputs are written to `./output/`:
   - `multilingual_review_analysis.csv`
   - `review_summary_stats.json`

## Production notes
- Replace sample data in `create_sample_data()` with your real CSV loader (e.g. `pd.read_csv('reviews.csv')`).
- Consider replacing heuristic sentiment with a transformer pipeline (see README comments in the source).
- Add unit tests and CI (GitHub Actions).
- Add logging and a Dockerfile for deployment.

## License
MIT
