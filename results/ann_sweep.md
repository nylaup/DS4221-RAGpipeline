# IVF vs brute force (334 queries, chunk-level recall@10)

| config | index | probe | n_lists | recall@10 | comparisons/q | ms/q | qps | build_s |
|---|---|---|---|---|---|---|---|---|
| section/384d | brute | - | - | 1.0 | 13985 | 1.135 | 880.7 | - |
| section/384d | ivf | 1 | 118 | 0.459 | 260 | 0.044 | 22721.0 | nan |
| section/384d | ivf | 2 | 118 | 0.608 | 402 | 0.076 | 13204.7 | nan |
| section/384d | ivf | 4 | 118 | 0.731 | 677 | 0.139 | 7171.7 | nan |
| section/384d | ivf | 8 | 118 | 0.824 | 1235 | 0.285 | 3511.8 | nan |
| section/384d | ivf | 16 | 118 | 0.899 | 2329 | 0.599 | 1669.5 | nan |
| section/384d | ivf | 32 | 118 | 0.954 | 4413 | 1.295 | 772.4 | nan |
| section/384d | ivf | 64 | 118 | 0.991 | 8371 | 2.877 | 347.6 | nan |
| section/384d | ivf | 118 | 118 | 1.0 | 14103 | 4.723 | 211.7 | nan |
| section/64d | brute | - | - | 1.0 | 13985 | 0.965 | 1036.2 | - |
| section/64d | ivf | 1 | 118 | 0.467 | 244 | 0.019 | 53679.1 | nan |
| section/64d | ivf | 2 | 118 | 0.631 | 367 | 0.027 | 37029.7 | nan |
| section/64d | ivf | 4 | 118 | 0.752 | 603 | 0.047 | 21156.1 | nan |
| section/64d | ivf | 8 | 118 | 0.85 | 1063 | 0.095 | 10577.6 | nan |
| section/64d | ivf | 16 | 118 | 0.92 | 1976 | 0.187 | 5337.6 | nan |
| section/64d | ivf | 32 | 118 | 0.971 | 3826 | 0.441 | 2267.3 | nan |
| section/64d | ivf | 64 | 118 | 0.993 | 7559 | 0.895 | 1117.4 | nan |
| section/64d | ivf | 118 | 118 | 1.0 | 14103 | 1.766 | 566.2 | nan |
