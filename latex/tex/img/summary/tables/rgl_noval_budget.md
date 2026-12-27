<!-- median over targets -->
| Method | nRMSE (seed mean) | Train GFLOPs | Inference kFLOPs/sample | Updates | Peak heap MiB | State KiB | Train x ref | Inference x ref |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Adam-Base | **0.312** | 40.98 | **6.72** | 292400 | 0.140 | 78.8 | 1.15 | 0.04 |
| FF-Base | 0.560 | **10.04** | 6.96 | 292400 | **0.054** | **26.3** | 0.28 | 0.04 |
| FF-RCT | 0.521 | 15.35 | 8.49 | 292400 | 0.064 | 31.4 | 0.43 | 0.05 |
| FF-RGL | 0.335 | 35.79 | 173.61 | **7900** | 1.422 | 145.9 | 1.00 | 1.00 |
| FF-RGL-NoVal | 0.336 | 41.19 | 173.61 | 9100 | 1.422 | 145.9 | 1.15 | 1.00 |
