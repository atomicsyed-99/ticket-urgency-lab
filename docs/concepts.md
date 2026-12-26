# Revision notes • Classical ML

## 1. Why a numerical feature vector?
A program sees a string, not its meaning. Tokenize by lowercase alphabetic words. Vocabulary comes exclusively from training tickets, retaining words that occur in two or more documents. For each word, define IDF = log((1 + N)/(1 + DF)) + 1. Here DF counts documents containing the word and N is the number of training documents. Multiply by word count and normalize each row by its Euclidean length. This reduces the advantage of long documents. Unknown words are ignored, and an all-unknown document produces zeros.

Example: in a fictional training set of four tickets, "payment" appears in two. Its IDF ≈1.51. If a ticket contains "payment" twice, the raw weighted value ≈3.02 before row normalization. Vocabulary and IDF cannot refresh from test tickets: that would leak held-out distribution information into features.

## 2. What logistic regression learns
For vector x and weights w, the logit z = w·x + b. The decision score p = 1/(1+exp(-z)) maps any real z into (0,1) mathematically. Example: for x=[0.8,0.6], w=[1,-1], b=0, the score is sigmoid(0.2)≈0.55. A cutoff of .5 marks it urgent. Lowering the cutoff may increase sensitivity but also alerts.

Log odds are linear: log(p/(1-p))=z. Each coefficient changes log odds by its value per unit feature, holding other features fixed. That does not establish causation. Our probabilities are not calibrated for real incidents.

## 3. Training and numerical stability
Mean binary cross-entropy plus L2 penalty is optimized. Per-record stable loss is max(z,0) - y*z + log(1 + exp(-abs(z))). This avoids exponent overflow for large logits. L2 discourages huge weights; we penalize weights, not bias. Gradients: dw = Xᵀ(p-y)/n + λw and db = mean(p-y). The update is w ← w - rate*dw, b ← b - rate*db.

For a single feature x=2, label y=1, w=b=0, p=.5. Ignoring penalty, dw=-1 and db=-.5. With rate=.1 the next weights are .1 and .05, increasing the score. The test suite uses finite differences to compare both weight and bias derivatives to the formula. A rate too large may cause oscillation; too small is slow.

## 4. Evaluation design
180 examples train features/weights; 60 validation examples select the threshold; 60 test examples assess the frozen choices. Different opening phrases by split and global text deduplication remove exact duplicates, but underlying phrase pools overlap. 15% of tickets deliberately draw the opposite class's reason; this introduces contradictory supervision and prevents treating the synthetic labels as ground truth for real urgency.

Positive = urgent. TP correctly escalated; FP unnecessary escalation; TN correctly routine; FN missed urgent. Recall = TP/(TP+FN), precision = TP/(TP+FP), F1 is their harmonic mean. Log loss measures probability quality; it does not depend on the decision threshold. Report all metrics and the cost of errors, not accuracy alone. A constant prevalence baseline is trained using training labels only.

Threshold grid (.05, .10, ... .95) minimizes 4*FN+FP on the validation set. The held-out run shows why a selected validation threshold can fail to improve cost on new data. Do not use test scores to change it without a fresh final test set.

## 5. Where to go next
- Plot the full loss history from fit and compare rates using training performance.
- Derive a multiclass softmax model for billing, delivery, outage and account, then test on newly generated data.
- Use a completely new ticket phrase family as a robustness split.
- For real deployment, evaluate subgroup performance, calibration and drift; offer a human review queue, not automatic irreversible actions.
