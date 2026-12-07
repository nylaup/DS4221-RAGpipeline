# IVF vs brute force (344 queries, chunk-level recall@10)

| config | index | probe | n_lists | recall@10 | comparisons/q | ms/q | qps | build_s |
|---|---|---|---|---|---|---|---|---|
| section/384d | brute | - | - | 1.0 | 13985 | 1.153 | 867.1 | - |
| section/384d | ivf | 1 | 118 | 0.459 | 260 | 0.045 | 22322.3 | nan |
| section/384d | ivf | 2 | 118 | 0.606 | 401 | 0.072 | 13833.9 | nan |
| section/384d | ivf | 4 | 118 | 0.731 | 678 | 0.136 | 7344.9 | nan |
| section/384d | ivf | 8 | 118 | 0.824 | 1236 | 0.307 | 3258.0 | nan |
| section/384d | ivf | 16 | 118 | 0.898 | 2329 | 0.707 | 1414.1 | nan |
| section/384d | ivf | 32 | 118 | 0.954 | 4412 | 1.383 | 723.0 | nan |
| section/384d | ivf | 64 | 118 | 0.99 | 8370 | 2.961 | 337.7 | nan |
| section/384d | ivf | 118 | 118 | 1.0 | 14103 | 4.882 | 204.8 | nan |
| section/64d | brute | - | - | 1.0 | 13985 | 0.993 | 1007.1 | - |
| section/64d | ivf | 1 | 118 | 0.465 | 244 | 0.019 | 53436.9 | nan |
| section/64d | ivf | 2 | 118 | 0.629 | 367 | 0.027 | 37184.5 | nan |
| section/64d | ivf | 4 | 118 | 0.753 | 602 | 0.05 | 20028.2 | nan |
| section/64d | ivf | 8 | 118 | 0.85 | 1064 | 0.093 | 10760.8 | nan |
| section/64d | ivf | 16 | 118 | 0.919 | 1979 | 0.184 | 5435.7 | nan |
| section/64d | ivf | 32 | 118 | 0.971 | 3828 | 0.379 | 2637.5 | nan |
| section/64d | ivf | 64 | 118 | 0.994 | 7560 | 0.879 | 1137.2 | nan |
| section/64d | ivf | 118 | 118 | 1.0 | 14103 | 1.906 | 524.6 | nan |
