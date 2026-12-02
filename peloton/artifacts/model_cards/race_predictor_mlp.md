# Model Card: Peloton Dual-Head Race Predictor
- **Modes**: Stage Top-5 probability and GC Podium probability after Stage N.
- **Chronological Split**: Train 1903-1991 · Val 1992-2008 · Test 2009-2025 · Forward 2026 (393 rows).
- **Test Metrics (GC Podium)**: Ensemble ROC-AUC 0.9575, Log-Loss 0.1946, Brier 0.0595.
- **Limits**: Never uses watts or team radios; historical rule/scoring shifts and crashes/illness are unmodeled. Strictly for educational analytics — not betting advice.
