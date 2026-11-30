# Implementation plan

1. Write the regex extractor and exercise it against three synthetic résumé files. Verify the generated root `output.json`.
2. Pin the Python dependencies, verify the downloaded IMDb CSV, and run the NLTK preprocessing, TextBlob baseline, Naive Bayes, and linear SVM on the full deduplicated corpus.
3. Verify the held-out metrics, plots, and row-level predictions. Document the local run and provide a manual GitHub Actions workflow that reproduces the analysis and uploads the generated outputs as artifacts.
