# Results

## BGL

### Full test split

| Method | Sessions | Precision | Recall | F1 | PR-AUC | TP/FP/FN | $ per 1M lines |
|---|---:|---:|---:|---:|---:|---|---:|
| LLM hybrid iforest-top5% + claude-haiku-5-5 | 10,000 | 0.17 | 0.09 | **0.12** | 0.10 | 66/330/652 | $0.15 |
| iforest · best-F1 threshold (uses train labels) | 10,000 | 0.07 | 0.20 | **0.11** | 0.10 | 145/1847/573 | ~$0 |
| iforest · unsupervised (top 1%) | 10,000 | 0.22 | 0.07 | **0.10** | 0.10 | 48/169/670 | ~$0 |
| logreg (supervised) · p >= 0.5 | 10,000 | 0.92 | 0.12 | **0.21** | 0.22 | 85/7/633 | ~$0 |
| pca · best-F1 threshold (uses train labels) | 10,000 | 0.09 | 1.00 | **0.16** | 0.11 | 718/7606/0 | ~$0 |
| pca · unsupervised (top 1%) | 10,000 | 0.10 | 0.97 | **0.18** | 0.11 | 697/6365/21 | ~$0 |

### Recall by failure type (types with >= 20 test sessions)

| Method | APPSEV (n=290) | KERNMNTF (n=152) | KERNTERM (n=105) | KERNMC (n=59) | KERNRTSP (n=35) | KERNREC (n=34) |
|---|---:|---:|---:|---:|---:|---:|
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
| iforest · best-F1 threshold (uses train labels) | 10,000 | 0.41 | 0.85 | **0.55** | 0.74 | 182/263/31 | ~$0 |
| iforest · unsupervised (top 1%) | 10,000 | 1.00 | 0.33 | **0.50** | 0.74 | 71/0/142 | ~$0 |
| logreg (supervised) · p >= 0.5 | 10,000 | 0.76 | 0.88 | **0.81** | 0.69 | 188/61/25 | ~$0 |
| pca · best-F1 threshold (uses train labels) | 10,000 | 0.64 | 0.52 | **0.57** | 0.33 | 110/62/103 | ~$0 |
| pca · unsupervised (top 1%) | 10,000 | 0.55 | 0.36 | **0.44** | 0.33 | 77/62/136 | ~$0 |

