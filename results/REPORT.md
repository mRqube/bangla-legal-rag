# Evaluation report (2026-12-26 01:36)

Test set: 72 questions (66 answerable, 6 unanswerable).
Retrieval judged against gold **sections**.

| Config | k | Answer accuracy | Citation accuracy | Number recall | Abstains when it should | Wrongly abstains | Hit@1 | Hit@k | MRR |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 4 | 12.1% | 0.0% | 12.3% | 66.7% | 63.6% | 1.5% | 1.5% | 1.5% |
| improved | 5 | 85.6% | 100.0% | 90.3% | 100.0% | 0.0% | 89.4% | 100.0% | 94.4% |

## Accuracy by question type

| Config | comparison | factual | numeric | paraphrase |
|---|---|---|---|---|
| baseline | 0.0% | 17.6% | 9.5% | 25.0% |
| improved | 33.3% | 97.1% | 83.3% | 100.0% |

**accuracy: baseline 12.1% → improved 85.6% (+73.5 points)**
