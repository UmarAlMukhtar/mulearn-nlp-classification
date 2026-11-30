"""Evaluate three sentiment classifiers on the supplied IMDb review dataset."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from html import unescape
import io
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from textblob.en.sentiments import PatternAnalyzer


SOURCE_SHA256 = "dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2"
MAX_SOURCE_BYTES = 100 * 1024 * 1024
LABELS = ("negative", "positive")
SEED = 42
TOKENIZER = RegexpTokenizer(r"[^\W_]+(?:'[^\W_]+)*")
HTML_TAG = re.compile(r"<(?:!--.*?--|/?[a-zA-Z][^<>]*)>", re.DOTALL)
URL = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)


@dataclass(frozen=True)
class Review:
    source_index: int
    text: str
    label: str


def clean_html(text):
    return HTML_TAG.sub(" ", unescape(text))


def normalize_review(text):
    text = URL.sub(" ", clean_html(text)).casefold().replace("’", "'")
    return " ".join(TOKENIZER.tokenize(text))


def load_reviews(path):
    with path.open("rb") as source:
        data = source.read(MAX_SOURCE_BYTES + 1)
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError("Source exceeds the 100 MiB input limit.")
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source SHA-256 differs from the supplied IMDb CSV.")

    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != ["review", "sentiment"]:
            raise ValueError("Expected CSV columns review,sentiment.")
        reviews = []
        for index, row in enumerate(reader):
            review, label = row["review"], row["sentiment"]
            if None in row or not review or not review.strip() or label not in LABELS:
                raise ValueError(f"Invalid review or label at source index {index}.")
            reviews.append(Review(index, review, label))
    if not reviews:
        raise ValueError("The source CSV has no reviews.")
    return reviews


def deduplicate_reviews(reviews):
    representatives = {}
    group_sizes = Counter()
    conflicts = set()
    empty_count = 0
    for review in reviews:
        normalized = normalize_review(review.text)
        if not normalized:
            empty_count += 1
            continue
        group_sizes[normalized] += 1
        first = representatives.setdefault(normalized, review)
        if first.label != review.label:
            conflicts.add(normalized)

    unique = {
        normalized: review
        for normalized, review in representatives.items()
        if normalized not in conflicts
    }
    conflict_count = sum(group_sizes[normalized] for normalized in conflicts)
    return unique, {
        "raw_rows": len(reviews),
        "raw_label_counts": dict(Counter(review.label for review in reviews)),
        "exact_duplicate_rows": len(reviews) - len({review.text for review in reviews}),
        "empty_normalized_rows": empty_count,
        "normalized_groups_before_conflict_removal": len(representatives),
        "conflicting_groups": len(conflicts),
        "conflicting_rows_removed": conflict_count,
        "nonconflicting_duplicate_rows_removed": (
            len(reviews) - empty_count - conflict_count - len(unique)
        ),
        "unique_rows": len(unique),
        "unique_label_counts": dict(Counter(review.label for review in unique.values())),
    }


def train_models(train_text, train_labels):
    vectorizer = TfidfVectorizer(
        tokenizer=TOKENIZER.tokenize,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_features=30_000,
    )
    features = vectorizer.fit_transform(train_text)
    models = {
        "multinomial_nb": MultinomialNB(alpha=1.0),
        "linear_svc": LinearSVC(C=1.0, random_state=SEED),
    }
    for model in models.values():
        model.fit(features, train_labels)
    return vectorizer, models


def classification_metrics(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=LABELS, average="macro", zero_division=0
    )
    per_precision, per_recall, per_f1, support = precision_recall_fscore_support(
        labels, predictions, labels=LABELS, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "per_class": {
            label: {
                "precision": float(per_precision[index]),
                "recall": float(per_recall[index]),
                "f1": float(per_f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(labels, predictions, labels=LABELS).tolist(),
    }


MODEL_NAMES = {
    "textblob": "TextBlob polarity",
    "multinomial_nb": "Multinomial Naive Bayes",
    "linear_svc": "Linear SVM",
}


def save_plots(output, model_metrics):
    figure, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(12, 4), layout="constrained")
    for axis, (key, name) in zip(axes, MODEL_NAMES.items()):
        ConfusionMatrixDisplay(
            confusion_matrix=np.asarray(model_metrics[key]["confusion_matrix"]),
            display_labels=LABELS,
        ).plot(ax=axis, cmap="Blues", colorbar=False, values_format="d")
        axis.set_title(name)
    figure.savefig(output / "confusion-matrices.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    metric_names = ("Accuracy", "Macro precision", "Macro recall", "Macro F1")
    metric_keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    positions = range(len(metric_keys))
    width = 0.24
    for index, (key, name) in enumerate(MODEL_NAMES.items()):
        bars = axis.bar(
            [position + (index - 1) * width for position in positions],
            [model_metrics[key][metric] for metric in metric_keys],
            width=width,
            label=name,
        )
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axis.set_xticks(list(positions), metric_names)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Held-out score")
    axis.legend(loc="lower right")
    figure.savefig(output / "model-comparison.png", dpi=150)
    plt.close(figure)


def evaluate(source, output):
    reviews, counts = deduplicate_reviews(load_reviews(source))
    train_text, test_text = train_test_split(
        list(reviews),
        test_size=0.2,
        random_state=SEED,
        stratify=[review.label for review in reviews.values()],
    )
    train_labels = [reviews[text].label for text in train_text]
    test_labels = [reviews[text].label for text in test_text]

    vectorizer, models = train_models(train_text, train_labels)
    test_features = vectorizer.transform(test_text)
    analyzer = PatternAnalyzer()
    polarities = [analyzer.analyze(clean_html(reviews[text].text)).polarity for text in test_text]
    predictions = {"textblob": ["positive" if score > 0 else "negative" for score in polarities]}
    predictions.update({name: model.predict(test_features) for name, model in models.items()})
    model_metrics = {
        name: classification_metrics(test_labels, prediction)
        for name, prediction in predictions.items()
    }
    report = {
        "source_sha256": SOURCE_SHA256,
        "dataset": counts,
        "split": {
            "seed": SEED,
            "test_fraction": 0.2,
            "stratified": True,
            "train_rows": len(train_labels),
            "test_rows": len(test_labels),
            "train_label_counts": dict(Counter(train_labels)),
            "test_label_counts": dict(Counter(test_labels)),
        },
        "method": {
            "normalization": "HTML entity decoding and tag removal, URL removal, case folding, "
            "NLTK RegexpTokenizer, whitespace joining, with negation kept",
            "deduplication": "Performed before splitting using exact normalized token strings. "
            "Conflicting groups are discarded and the first source row represents each retained group.",
            "tfidf": {
                "fit_on": "training reviews only",
                "ngram_range": [1, 2],
                "min_df": 2,
                "max_features": 30_000,
                "vocabulary_size": len(vectorizer.vocabulary_),
            },
            "multinomial_nb": {"alpha": 1.0},
            "linear_svc": {"C": 1.0, "random_state": SEED},
            "textblob": {
                "analyzer": "PatternAnalyzer on original held-out reviews with HTML cleaned",
                "decision": "positive when polarity > 0, negative otherwise",
                "zero_polarity_label": "negative",
                "zero_polarity_count": sum(score == 0 for score in polarities),
            },
            "confusion_matrix_label_order": list(LABELS),
            "confusion_matrix_axes": "true labels in rows, predicted labels in columns",
        },
        "models": model_metrics,
    }

    output.mkdir(parents=True, exist_ok=True)
    report_json = json.dumps(report, indent=2) + "\n"
    (output / "metrics.json").write_text(report_json, encoding="utf-8")
    save_plots(output, model_metrics)
    with (output / "heldout-predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["review_sha256", "label", *MODEL_NAMES, "source_index"])
        for row, text in enumerate(test_text):
            writer.writerow([
                hashlib.sha256(text.encode("utf-8")).hexdigest(),
                test_labels[row],
                *(predictions[name][row] for name in MODEL_NAMES),
                reviews[text].source_index,
            ])
    print(report_json, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/IMDBDataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        evaluate(args.input, args.output)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Sentiment evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
