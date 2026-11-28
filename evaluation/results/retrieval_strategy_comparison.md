# Retrieval Strategy Comparison

Development set results (24 questions)

| Strategy | R@1 | R@3 | R@5 | R@10 | MRR | Median latency | p95 latency | Failures |
| -------- | --: | --: | --: | ---: | --: | -------------: | ----------: | -------: |
| fairss_dense_raw | 33.3% | 66.7% | 66.7% | 75.0% | 0.4844 | 186.8ms | 265.1ms | 6 |
| fairss_dense_normalized | 37.5% | 66.7% | 66.7% | 75.0% | 0.5052 | 228.2ms | 281.6ms | 6 |
| bm25_only | 58.3% | 75.0% | 75.0% | 75.0% | 0.6528 | 50.7ms | 117.1ms | 6 |
| fusion_raw | 33.3% | 66.7% | 75.0% | 79.2% | 0.5139 | 210.3ms | 254.7ms | 5 |
| fusion_normalized | 37.5% | 62.5% | 75.0% | 83.3% | 0.5292 | 59.7ms | 199.1ms | 4 |
| fusion_entity | 33.3% | 62.5% | 75.0% | 87.5% | 0.5130 | 81.8ms | 139.3ms | 3 |

## Results by Failure Category

### embedding_weakness

| Strategy | R@5 | R@10 | MRR | Failures |
| -------- | --: | ---: | --: | -------: |
| fairss_dense_raw | 0.0% | 33.3% | 0.0486 | 4 |
| fairss_dense_normalized | 0.0% | 33.3% | 0.0486 | 4 |
| bm25_only | 50.0% | 50.0% | 0.3056 | 3 |
| fusion_raw | 33.3% | 50.0% | 0.1528 | 3 |
| fusion_normalized | 16.7% | 50.0% | 0.0972 | 3 |
| fusion_entity | 16.7% | 66.7% | 0.1157 | 2 |

### query_too_broad

| Strategy | R@5 | R@10 | MRR | Failures |
| -------- | --: | ---: | --: | -------: |
| fairss_dense_raw | 0.0% | 0.0% | 0.0000 | 1 |
| fairss_dense_normalized | 0.0% | 0.0% | 0.0000 | 1 |
| bm25_only | 0.0% | 0.0% | 0.0000 | 1 |
| fusion_raw | 0.0% | 0.0% | 0.0000 | 1 |
| fusion_normalized | 100.0% | 100.0% | 0.5000 | 0 |
| fusion_entity | 100.0% | 100.0% | 0.5000 | 0 |

### chunking_failure

| Strategy | R@5 | R@10 | MRR | Failures |
| -------- | --: | ---: | --: | -------: |
| fairss_dense_raw | 0.0% | 0.0% | 0.0000 | 1 |
| fairss_dense_normalized | 0.0% | 0.0% | 0.0000 | 1 |
| bm25_only | 0.0% | 0.0% | 0.0000 | 1 |
| fusion_raw | 0.0% | 0.0% | 0.0000 | 1 |
| fusion_normalized | 0.0% | 0.0% | 0.0000 | 1 |
| fusion_entity | 0.0% | 0.0% | 0.0000 | 1 |

### other

| Strategy | R@5 | R@10 | MRR | Failures |
| -------- | --: | ---: | --: | -------: |
| fairss_dense_raw | 100.0% | 100.0% | 0.7083 | 0 |
| fairss_dense_normalized | 100.0% | 100.0% | 0.7396 | 0 |
| bm25_only | 93.8% | 93.8% | 0.8646 | 1 |
| fusion_raw | 100.0% | 100.0% | 0.7135 | 0 |
| fusion_normalized | 100.0% | 100.0% | 0.7260 | 0 |
| fusion_entity | 100.0% | 100.0% | 0.6948 | 0 |
