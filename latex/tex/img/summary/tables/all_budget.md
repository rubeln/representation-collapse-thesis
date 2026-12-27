<!-- median over targets -->
| Method | nRMSE (seed mean) | Train GFLOPs | Inference kFLOPs/sample | Updates | Peak heap MiB | State KiB | Train x ref | Inference x ref |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Adam-Base | **0.292** | 40.98 | **6.72** | 292400 | 0.140 | 78.8 | 1.00 | 1.00 |
| Adam-Base-MB32 | 0.301 | 12.46 | **6.72** | 9200 | 0.209 | 78.8 | 0.30 | 1.00 |
| FF-Base | 0.566 | **10.04** | 6.96 | 292400 | **0.054** | **26.3** | 0.25 | 1.04 |
| FF-RCT | 0.535 | 15.35 | 8.49 | 292400 | 0.064 | 31.4 | 0.37 | 1.26 |
| FF-RGL | 0.344 | 41.19 | 173.61 | **9100** | 1.422 | 145.9 | 1.01 | 25.83 |
