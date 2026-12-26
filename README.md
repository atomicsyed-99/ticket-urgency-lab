# Ticket Urgency Lab
### From raw text to an evaluated ML classifier — no ML frameworks

Can a tiny, interpretable classifier prioritize support tickets better than the "everything is routine" baseline? This original teaching project implements the full experimental pipeline using Python's standard library.

```mermaid
flowchart LR
    A[Synthetic tickets] --> B[Separate train/validation/test]
    B --> C[Fit TF-IDF on train only]
    C --> D[Gradient descent]
    D --> E[Choose threshold on validation]
    E --> F[Evaluate once on test]
```

## Run
Python 3.11+; no installation, paid API, or GPU.

```sh
python3 -m unittest discover -s tests -v
python3 triage.py --output results/seed19.json
python3 triage.py --predict "checkout unavailable on mobile app"
```

The last command returns a probability-like score (not a calibrated real-world probability), the selected threshold, and the predicted class.

## Reproducible result

Seed 19, 180 training + 60 validation + 60 test tickets:

| Test method | Accuracy | Precision | Recall | F1 | Log loss | False negatives |
|---|---:|---:|---:|---:|---:|---:|
| Training prevalence baseline | 0.650 | 0.000 | 0.000 | 0.000 | 0.662 | 21 |
| Logistic, cutoff 0.50 | 0.833 | 0.720 | 0.857 | 0.783 | 0.530 | 3 |
| Logistic, validation cutoff 0.40 | 0.800 | 0.667 | 0.857 | 0.750 | 0.530 | 3 |

The default classification threshold happened to outperform the tuned one on held-out data: seven versus nine false alerts, same missed cases. This is a lesson about validation noise, not grounds to retune on the test set. With illustrative cost 4 per miss and 1 per false alert, test costs were 84, 19 and 21 respectively. Training objective decreased from 0.693 to 0.559.

## Explore
- [Concepts and worked example](docs/concepts.md)
- [Teaching exercise and review checklist](docs/exercise.md)
- [Reproducible machine-readable results](results/seed19.json)
- [LinkedIn draft](docs/linkedin.md)

## Course map

| Lesson | Demonstrated slice | Not covered here |
|---|---|---|
| [01.08 Optimization](https://aiengineeringfromscratch.com/learn/math-foundations/optimization) | batch gradient descent and loss curve endpoints | momentum, Adam and learning-rate schedules |
| [02.03 Logistic Regression](https://aiengineeringfromscratch.com/learn/ml-fundamentals/logistic-regression) | stable sigmoid, binary loss, analytical gradients | multiclass softmax |
| [02.08 Feature Engineering](https://aiengineeringfromscratch.com/learn/ml-fundamentals/feature-engineering) | train-only TF-IDF and normalization | categorical/numeric transforms and selection |
| [02.09 Model Evaluation](https://aiengineeringfromscratch.com/learn/ml-fundamentals/model-evaluation) | splits, baseline, confusion matrix, F1, log loss, cutoff selection | ROC-AUC, cross-validation and regression metrics |

These are practical slices, not completed course lessons. Independent, original AI-assisted educational project; not endorsed by the course. No actual employer, customer or ticket data. Template reuse and noisy generated labels limit generalization; no claims about production use. Review and validate before using any code to prioritize real-world cases.
