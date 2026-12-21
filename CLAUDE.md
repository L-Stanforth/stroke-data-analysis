# stroke-data-analysis

Exploratory analysis and baseline classification models on the Kaggle stroke dataset (5,110 rows). Portfolio project, **not a clinical tool**. Package: `stroke` (src layout, uv, Python 3.12).

## Commands
```bash
uv sync --locked                 # install
uv run stroke download           # fetch + SHA-256 check the Kaggle CSV (not committed)
uv run stroke eda                # reports/eda_summary.md + figures
uv run stroke train              # reports/metrics.json, model_report.md, figure
uv run stroke all                # both; works from any directory
uv run pytest                    # tests (fast, no CSV needed)
uv run ruff check . && uv run ruff format --check .
```

## Architecture
`data.py` (load + validate, raises `DataLoadError`) -> `clean.py` (pure functions) -> `eda.py` / `model.py` -> `cli.py`. Paths, feature lists and `RANDOM_STATE` live in `config.py`; paths come from `__file__`, never the cwd.

## Conventions
- Type hints, docstrings, `logging` (no `print`), `pathlib`, exceptions rather than `None`.
- Tests use small in-memory fixtures in `tests/conftest.py`; never read the full CSV.
- British English in docs, dates DD/MM/YYYY. Conventional Commits, feature branches, no push without asking.
- `reports/*.md`, `reports/metrics.json` and `reports/figures/*.png` are committed (README links to them); regenerate with `uv run stroke all`.

## Gotchas
- **Leakage:** never impute or scale in `clean.py`. BMI NaNs (201) are imputed by the median imputer inside the model pipeline so it is fitted on training folds only.
- **Imbalance (4.9% stroke):** stratified split and CV, `class_weight="balanced"`, select by PR-AUC. Never report accuracy.
- **Gender "Other":** one row, dropped in `clean.py` (cannot be learned from and breaks one-hot CV folds).
- **"Unknown" smoking** (1,544 rows) is kept as its own category.
- `to_display_labels()` (0/1 -> No/Yes) is for display only; models use numeric columns.
- Metrics must be deterministic: keep `random_state=RANDOM_STATE` on every splitter and estimator.
- `.env` is empty and gitignored; no config needed.

## Agent skills

### Issue tracker

Issues live in this repo's GitHub Issues, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default triage labels (needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root, created when first needed. See `docs/agents/domain.md`.
