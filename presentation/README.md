# Presentation

`DataKoala_Employee_Attrition_Prediction.pptx` — a 16-slide deck for the project, built entirely from the repo's own results (`docs/results.md`, `reports/results/`, `reports/figures/`). No numbers are invented; content is reviewed against `docs/results.md`.

## Regenerating

```bash
cd presentation
npm install
python make_deck_charts.py       # regenerates assets/ from reports/results/baseline/
node build_deck.js                # writes the .pptx
node apply_theme_run.js           # bakes the theme's colors/fonts into the file (needs NODE_PATH set to this folder's node_modules on some setups)
```

- `make_deck_charts.py` — re-renders a few charts for slide use (clean column labels, tuning/weighting comparisons, threshold trade-off) using `scripts/viz_style.py`, so they match `reports/figures/` exactly. Reads `reports/results/baseline/`, never recomputes anything.
- `build_deck.js` — builds the deck (pptxgenjs): theme, icons (react-icons + sharp), all 16 slides.
- `assets/` — the charts `make_deck_charts.py` produces; committed so the deck can be rebuilt without rerunning the whole pipeline.
