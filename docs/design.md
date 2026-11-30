# Design

The résumé extractor applies Python regular expressions to the three local plain-text samples and writes a JSON record of discovered contact strings for each input. The synthetic samples exercise common U.S. and international syntax.

The sentiment program reads the task-supplied `review,sentiment` CSV. It preprocesses text with NLTK and groups reviews by normalized token sequence before drawing a stratified 80/20 split with seed 42. The pipeline collapses same-label duplicates and removes groups with conflicting labels. Grouping before the split prevents identical token sequences from appearing on both sides.

The supervised models share training-fitted TF-IDF unigram and bigram features. TextBlob provides a lexicon baseline and predicts positive only for polarity above zero. All three models are scored on the same held-out reviews using accuracy, macro-averaged precision, recall, and F1, and per-class scores. The output records metrics, two plots, and row-level predictions with review text omitted.
