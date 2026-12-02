# Peloton Model Artifacts

Drop `peloton_artifacts.zip` exported from Google Colab (`07_export_artifacts.ipynb`) into this directory:

```bash
unzip -o peloton_artifacts.zip -d peloton/artifacts/
python3 run.py serve
```

The FastAPI backend validates `manifest.json` (version, feature schema, and required artifact files) at startup and degrades gracefully to a persistence/fuzzy fallback if any artifact is missing.
