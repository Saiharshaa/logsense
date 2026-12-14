# Results

## BGL

### Full test split

| Method | Sessions | Precision | Recall | F1 | PR-AUC | TP/FP/FN | $ per 1M lines |
|---|---:|---:|---:|---:|---:|---|---:|
| iforest · best-F1 threshold (uses train labels) | 10,000 | 0.07 | 0.20 | **0.11** | 0.10 | 145/1847/573 | ~$0 |
| iforest · unsupervised (top 1%) | 10,000 | 0.22 | 0.07 | **0.10** | 0.10 | 48/169/670 | ~$0 |
| logreg (supervised) · p >= 0.5 | 10,000 | 0.92 | 0.12 | **0.21** | 0.22 | 85/7/633 | ~$0 |
| pca · best-F1 threshold (uses train labels) | 10,000 | 0.09 | 1.00 | **0.16** | 0.11 | 718/7606/0 | ~$0 |
| pca · unsupervised (top 1%) | 10,000 | 0.10 | 0.97 | **0.18** | 0.11 | 697/6365/21 | ~$0 |

### Recall by failure type (full test split)

| Method | APPOUT (n=4) | APPRES (n=15) | APPSEV (n=290) | APPTO (n=13) | APPTORUS (n=1) | APPUNAV (n=7) | KERNCON (n=3) | KERNDTLB (n=5) | KERNMC (n=59) | KERNMICRO (n=8) | KERNMNT (n=5) | KERNMNTF (n=152) | KERNNOETH (n=2) | KERNPAN (n=2) | KERNPOW (n=2) | KERNPROG (n=2) | KERNREC (n=34) | KERNRTSP (n=35) | KERNSOCK (n=9) | KERNTERM (n=105) | LINKIAP (n=7) | LINKPAP (n=2) | MASABNORM (n=6) | MASNORM (n=1) | MONILL (n=1) | MONNULL (n=1) | MONPOW (n=3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| iforest · best-F1 threshold (uses train labels) | 0% | 0% | 10% | 8% | 100% | 43% | 67% | 80% | 80% | 25% | 60% | 11% | 100% | 100% | 50% | 100% | 3% | 71% | 100% | 12% | 71% | 100% | 67% | 100% | 0% | 100% | 67% |
| iforest · unsupervised (top 1%) | 0% | 0% | 2% | 0% | 0% | 0% | 33% | 40% | 41% | 0% | 0% | 2% | 100% | 0% | 0% | 50% | 0% | 40% | 22% | 1% | 14% | 0% | 0% | 0% | 0% | 100% | 33% |
| logreg (supervised) · p >= 0.5 | 0% | 0% | 3% | 0% | 0% | 71% | 0% | 80% | 56% | 12% | 0% | 3% | 50% | 0% | 0% | 0% | 0% | 97% | 22% | 12% | 43% | 0% | 0% | 100% | 0% | 100% | 33% |
| pca · best-F1 threshold (uses train labels) | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| pca · unsupervised (top 1%) | 100% | 100% | 100% | 100% | 100% | 0% | 100% | 80% | 100% | 100% | 100% | 100% | 50% | 100% | 100% | 50% | 100% | 80% | 100% | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

