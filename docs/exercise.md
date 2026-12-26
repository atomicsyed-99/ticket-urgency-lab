# Teaching exercise (45–60 minutes)
Prerequisites: Python lists, basic logarithms, vectors.

1. Run the baseline, trained and validation-tuned models. Explain why an all-routine classifier can reach 65% accuracy.
2. Hand-calculate a sigmoid score at z=0 and the class at thresholds .4 and .6.
3. Inspect Tfidf.fit and explain why learning IDF before the split is wrong.
4. Read the gradient check. Replace the analytical bias gradient with 0 temporarily and show the test catches it. Restore.
5. Add a deliberately different family of urgent and non-urgent phrases to a separate robustness set. Do not train on these. Report where the model fails.
6. Increase the cost of false negatives from 4 to 8, select only using validation, and prepare a new unused test set.

## Answer key
1. 39/60 test examples are routine; it misses every urgent ticket.
2. sigmoid(0)=0.5; urgent at .4, routine at .6.
3. IDF incorporates held-out document frequencies; it should be fit only on train.
4. The derivative is the mean residual; it generally is nonzero. Finite differences approximate it independently.
5. Expect failures on out-of-vocabulary words and changed phrasing; measure rather than assume.
6. Higher miss cost can favor lower cutoffs, but finite-sample results may tie or vary; report precision, recall, false negatives and cost.

Acceptance: run all tests, explain the gradient and the three splits unaided, submit robustness metrics and limitations. This is independent supplementary instruction, not the course's official grading.
