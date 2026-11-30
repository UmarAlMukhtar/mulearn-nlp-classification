import unittest

from sentiment import (
    Review,
    classification_metrics,
    deduplicate_reviews,
    normalize_review,
    train_models,
)


class SentimentTests(unittest.TestCase):
    def test_normalization_preserves_negation(self):
        self.assertEqual(
            normalize_review("I CAN’T &lt;br&gt; say <em>NOT</em> good. https://example.com/a"),
            "i can't say not good",
        )

    def test_deduplication_keeps_first_and_removes_conflicting_groups(self):
        first = Review(0, "Great!", "positive")
        reviews, stats = deduplicate_reviews([
            first,
            Review(1, "<br> GREAT", "positive"),
            Review(2, "Bad.", "negative"),
            Review(3, "BAD!", "positive"),
            Review(4, "bad", "negative"),
            Review(5, "<br>", "negative"),
        ])
        self.assertEqual(reviews, {"great": first})
        self.assertEqual(stats["conflicting_groups"], 1)
        self.assertEqual(stats["conflicting_rows_removed"], 3)
        self.assertEqual(stats["nonconflicting_duplicate_rows_removed"], 1)
        self.assertEqual(stats["empty_normalized_rows"], 1)

    def test_vocabulary_stays_training_only(self):
        vectorizer, models = train_models(
            ["not good", "not good", "very good", "very good"],
            ["negative", "negative", "positive", "positive"],
        )
        heldout = vectorizer.transform(["heldout heldout"])
        self.assertNotIn("heldout", vectorizer.vocabulary_)
        self.assertEqual(heldout.nnz, 0)
        self.assertIn("not good", vectorizer.vocabulary_)
        self.assertEqual(set(models), {"multinomial_nb", "linear_svc"})

    def test_metrics_include_zero_precision_and_fixed_matrix_order(self):
        result = classification_metrics(
            ["negative", "negative", "positive", "positive"], ["negative"] * 4
        )
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["macro_precision"], 0.25)
        self.assertEqual(result["macro_recall"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        self.assertEqual(result["per_class"]["positive"]["precision"], 0)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [2, 0]])


if __name__ == "__main__":
    unittest.main()
