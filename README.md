# NLP in Practice Task 1

μLearn · #ai #cl-ai-nlpclassification · 200 Karma

This project extracts phone numbers and email addresses from three synthetic résumés with Python's `re` module. It also compares TextBlob, multinomial Naive Bayes, and a linear support vector classifier on the supplied IMDb review CSV.

## Run locally

Use Python 3.12 from the project root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python resume_extractor.py
```

The three input files are in [samples/](samples/). The extractor writes an array of objects with `filename`, `emails`, and `phones` fields to [output.json](output.json). The fixtures use reserved `example.com` addresses and examples with U.S. 555-01xx numbers. The regex supports common U.S. formats and an explicit international prefix. U.S. matches normalize to the `+1` format so duplicate representations collapse. Matches indicate syntax only.

Download the [task-supplied IMDb CSV](https://drive.google.com/uc?export=download&id=1QtBFsKe13SzgKomT3RGjwKig80hHjGqD) to `data/IMDBDataset.csv`, then run:

```sh
sha256sum --check <<'CHECKSUM'
dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2  data/IMDBDataset.csv
CHECKSUM
python sentiment.py
```

Use `python sentiment.py --input data/IMDBDataset.csv --output results` to specify the default paths explicitly.

The supplied file is 66,212,309 bytes and has 50,000 reviews with 25,000 positive and 25,000 negative labels. Its columns are `review` and `sentiment`. The experiment uses a new split of this CSV. The raw dataset stays local because the task source gives no redistribution license. Dataset credit goes to Andrew L. Maas and colleagues (2011). [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) · [Zenodo record 7928582](https://zenodo.org/records/7928582)

## Sentiment experiment

NLTK tokenizes normalized reviews. Identical normalized token sequences are grouped before splitting, same-label duplicates are collapsed, and groups with conflicting labels are removed. The remaining corpus is split 80/20 with stratification and seed 42. TF-IDF features use unigrams and bigrams with `min_df=2` and at most 30,000 features. The vocabulary and IDF weights are learned from training reviews only.

TextBlob uses lexicon polarity on the held-out reviews. A score above zero predicts positive and all other scores, including neutral scores, predict negative. Multinomial Naive Bayes uses `alpha=1` and the linear SVM uses `C=1`. All three models share the same held-out rows. Both NLTK's regex tokenizer and TextBlob's polarity analyzer run without extra corpus downloads.

## Results

Deduplication removed 424 rows with identical normalized token sequences and no conflicting labels. The 49,576 unique reviews yielded 39,660 training reviews and 9,916 held-out reviews in the stratified split with seed 42.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| TextBlob | 0.6989 | 0.7669 | 0.6979 | 0.6777 |
| Multinomial Naive Bayes | 0.8834 | 0.8836 | 0.8834 | 0.8834 |
| Linear SVM | 0.9082 | 0.9084 | 0.9082 | 0.9082 |

![Held-out accuracy, macro precision, macro recall, and macro F1 by model](results/model-comparison.png)

![Confusion matrices for TextBlob, multinomial Naive Bayes, and linear SVM](results/confusion-matrices.png)

## Outputs and verification

- [output.json](output.json) records the generated contact matches for all three synthetic résumés.
- [metrics.json](results/metrics.json) records accuracy, macro-averaged precision, recall, and F1, and per-class scores.
- [heldout-predictions.csv](results/heldout-predictions.csv) records held-out predictions and labels with review text omitted.

On November 30, 2026, all six unit tests passed and both scripts completed locally on Python 3.12. The manual workflow can reproduce the analysis and uploads the generated files as the `analysis-results` artifact. GitHub Actions execution is pending. [Workflow configuration](.github/workflows/analysis.yml)

Metrics describe one held-out split. Near-duplicate wording can still cross the split, and performance on other domains may differ. The regex exercise covers representative formats and does not validate contact ownership or deliverability.

See the [design](docs/design.md) and [implementation plan](docs/plan.md). Codex assisted with implementation, documentation, and verification.
