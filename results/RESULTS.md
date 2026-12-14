# Results

## BGL

### Full test split

| Method | Sessions | Precision | Recall | F1 | PR-AUC | TP/FP/FN | $ per 1M lines |
|---|---:|---:|---:|---:|---:|---|---:|
| ENSEMBLE LLM claude-haiku-5-5 zero-shot · threshold calibrated on 1k train OR iforest · unsupervised (top 1%) | 10,000 | 0.39 | 0.69 | **0.50** | 0.45 | 492/773/226 | $2.11 |
| LLM claude-haiku-5-5 few-shot | 10,000 | 0.19 | 1.00 | **0.31** | 0.48 | 718/3155/0 | $2.09 |
| LLM claude-haiku-5-5 zero-shot | 10,000 | 0.11 | 1.00 | **0.20** | 0.45 | 718/5602/0 | $2.11 |
| LLM claude-haiku-5-5 zero-shot · threshold calibrated on 1k train | 10,000 | 0.43 | 0.65 | **0.52** | 0.45 | 466/608/252 | $2.11 |
| LLM hybrid iforest-top5% + claude-haiku-5-5 | 10,000 | 0.17 | 0.09 | **0.12** | 0.10 | 66/330/652 | $0.15 |
| iforest · best-F1 threshold (uses train labels) | 10,000 | 0.07 | 0.20 | **0.11** | 0.10 | 145/1847/573 | ~$0 |
| iforest · unsupervised (top 1%) | 10,000 | 0.22 | 0.07 | **0.10** | 0.10 | 48/169/670 | ~$0 |
| logreg (supervised) · p >= 0.5 | 10,000 | 0.92 | 0.12 | **0.21** | 0.22 | 85/7/633 | ~$0 |
| pca · best-F1 threshold (uses train labels) | 10,000 | 0.09 | 1.00 | **0.16** | 0.11 | 718/7606/0 | ~$0 |
| pca · unsupervised (top 1%) | 10,000 | 0.10 | 0.97 | **0.18** | 0.11 | 697/6365/21 | ~$0 |

### Same 2,000-session subset as `LLM claude-sonnet-5-5 zero-shot (subset 2000)`

| Method | Sessions | Precision | Recall | F1 | PR-AUC | TP/FP/FN | $ per 1M lines |
|---|---:|---:|---:|---:|---:|---|---:|
| ENSEMBLE LLM claude-haiku-5-5 zero-shot · threshold calibrated on 1k train OR iforest · unsupervised (top 1%) | 2,000 | 0.37 | 0.70 | **0.48** | 0.42 | 90/154/39 | $2.11 |
| LLM claude-haiku-5-5 few-shot | 2,000 | 0.17 | 1.00 | **0.29** | 0.46 | 129/633/0 | $2.09 |
| LLM claude-haiku-5-5 zero-shot | 2,000 | 0.10 | 1.00 | **0.19** | 0.42 | 129/1111/0 | $2.11 |
| LLM claude-haiku-5-5 zero-shot · threshold calibrated on 1k train | 2,000 | 0.40 | 0.65 | **0.50** | 0.42 | 84/125/45 | $2.11 |
| LLM claude-sonnet-5-5 zero-shot (subset 2000) | 2,000 | 0.17 | 1.00 | **0.29** | 0.55 | 129/645/0 | $40.89 |
| LLM hybrid iforest-top5% + claude-haiku-5-5 | 2,000 | 0.19 | 0.12 | **0.14** | 0.13 | 15/63/114 | $0.15 |
| iforest · best-F1 threshold (uses train labels) | 2,000 | 0.07 | 0.23 | **0.11** | 0.12 | 30/380/99 | ~$0 |
| iforest · unsupervised (top 1%) | 2,000 | 0.28 | 0.09 | **0.13** | 0.12 | 11/29/118 | ~$0 |
| logreg (supervised) · p >= 0.5 | 2,000 | 0.94 | 0.12 | **0.21** | 0.21 | 15/1/114 | ~$0 |
| pca · best-F1 threshold (uses train labels) | 2,000 | 0.08 | 1.00 | **0.15** | 0.10 | 129/1520/0 | ~$0 |
| pca · unsupervised (top 1%) | 2,000 | 0.09 | 0.98 | **0.17** | 0.10 | 126/1268/3 | ~$0 |

### Recall by failure type (types with >= 20 test sessions)

| Method | APPSEV (n=290) | KERNMNTF (n=152) | KERNTERM (n=105) | KERNMC (n=59) | KERNRTSP (n=35) | KERNREC (n=34) |
|---|---:|---:|---:|---:|---:|---:|
| ENSEMBLE LLM claude-haiku-5-5 zero-shot · threshold calibrated on 1k train OR iforest · unsupervised (top 1%) | 48% | 94% | 90% | 75% | 86% | 91% |
| LLM claude-haiku-5-5 few-shot | 100% | 100% | 100% | 100% | 100% | 100% |
| LLM claude-haiku-5-5 zero-shot | 100% | 100% | 100% | 100% | 100% | 100% |
| LLM claude-haiku-5-5 zero-shot · threshold calibrated on 1k train | 47% | 93% | 90% | 59% | 66% | 91% |
| LLM hybrid iforest-top5% + claude-haiku-5-5 | 3% | 4% | 1% | 56% | 46% | 0% |
| iforest · best-F1 threshold (uses train labels) | 10% | 11% | 12% | 80% | 71% | 3% |
| iforest · unsupervised (top 1%) | 2% | 2% | 1% | 41% | 40% | 0% |
| logreg (supervised) · p >= 0.5 | 3% | 3% | 12% | 56% | 97% | 0% |
| pca · best-F1 threshold (uses train labels) | 100% | 100% | 100% | 100% | 100% | 100% |
| pca · unsupervised (top 1%) | 100% | 100% | 95% | 100% | 80% | 100% |

## HDFS

### Full test split

| Method | Sessions | Precision | Recall | F1 | PR-AUC | TP/FP/FN | $ per 1M lines |
|---|---:|---:|---:|---:|---:|---|---:|
| ENSEMBLE LLM claude-haiku-5-5 zero-shot OR iforest · unsupervised (top 1%) | 10,000 | 0.99 | 0.72 | **0.83** | 0.74 | 154/2/59 | $4.58 |
| LLM claude-haiku-5-5 few-shot | 10,000 | 1.00 | 0.60 | **0.75** | 0.79 | 128/0/85 | $5.81 |
| LLM claude-haiku-5-5 zero-shot | 10,000 | 0.98 | 0.61 | **0.75** | 0.67 | 129/2/84 | $4.58 |
| LLM claude-haiku-5-5 zero-shot · threshold calibrated on 1k train | 10,000 | 1.00 | 0.18 | **0.31** | 0.67 | 39/0/174 | $4.58 |
| LLM hybrid iforest-top5% + claude-haiku-5-5 | 10,000 | 1.00 | 0.59 | **0.74** | 0.83 | 126/0/87 | $0.22 |
| iforest · best-F1 threshold (uses train labels) | 10,000 | 0.41 | 0.85 | **0.55** | 0.74 | 182/263/31 | ~$0 |
| iforest · unsupervised (top 1%) | 10,000 | 1.00 | 0.33 | **0.50** | 0.74 | 71/0/142 | ~$0 |
| logreg (supervised) · p >= 0.5 | 10,000 | 0.76 | 0.88 | **0.81** | 0.69 | 188/61/25 | ~$0 |
| pca · best-F1 threshold (uses train labels) | 10,000 | 0.64 | 0.52 | **0.57** | 0.33 | 110/62/103 | ~$0 |
| pca · unsupervised (top 1%) | 10,000 | 0.55 | 0.36 | **0.44** | 0.33 | 77/62/136 | ~$0 |

### Same 2,000-session subset as `LLM claude-sonnet-5-5 zero-shot (subset 2000)`

| Method | Sessions | Precision | Recall | F1 | PR-AUC | TP/FP/FN | $ per 1M lines |
|---|---:|---:|---:|---:|---:|---|---:|
| ENSEMBLE LLM claude-haiku-5-5 zero-shot OR iforest · unsupervised (top 1%) | 2,000 | 0.97 | 0.78 | **0.87** | 0.78 | 39/1/11 | $4.58 |
| LLM claude-haiku-5-5 few-shot | 2,000 | 1.00 | 0.62 | **0.77** | 0.85 | 31/0/19 | $5.82 |
| LLM claude-haiku-5-5 zero-shot | 2,000 | 0.97 | 0.66 | **0.79** | 0.72 | 33/1/17 | $4.58 |
| LLM claude-haiku-5-5 zero-shot · threshold calibrated on 1k train | 2,000 | 1.00 | 0.14 | **0.25** | 0.72 | 7/0/43 | $4.58 |
| LLM claude-sonnet-5-5 zero-shot (subset 2000) | 2,000 | 0.84 | 0.64 | **0.73** | 0.81 | 32/6/18 | $91.12 |
| LLM hybrid iforest-top5% + claude-haiku-5-5 | 2,000 | 1.00 | 0.62 | **0.77** | 0.86 | 31/0/19 | $0.25 |
| iforest · best-F1 threshold (uses train labels) | 2,000 | 0.42 | 0.88 | **0.57** | 0.77 | 44/60/6 | ~$0 |
| iforest · unsupervised (top 1%) | 2,000 | 1.00 | 0.34 | **0.51** | 0.77 | 17/0/33 | ~$0 |
| logreg (supervised) · p >= 0.5 | 2,000 | 0.80 | 0.88 | **0.84** | 0.79 | 44/11/6 | ~$0 |
| pca · best-F1 threshold (uses train labels) | 2,000 | 0.71 | 0.54 | **0.61** | 0.41 | 27/11/23 | ~$0 |
| pca · unsupervised (top 1%) | 2,000 | 0.65 | 0.40 | **0.49** | 0.41 | 20/11/30 | ~$0 |

