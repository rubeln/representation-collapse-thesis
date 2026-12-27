<!-- median over targets -->
| Method | nRMSE (seed mean) | Train GFLOPs | Inference kFLOPs/sample | Updates | Peak heap MiB | State KiB | Train x ref | Inference x ref |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Adam-Base | **0.292** | 40.98 | **6.72** | 292400 | **0.140** | **78.8** | 1.00 | 1.00 |
| Adam-Base-MB32 | 0.301 | **12.46** | **6.72** | **9200** | 0.209 | **78.8** | 0.30 | 1.00 |
