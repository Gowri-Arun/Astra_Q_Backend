# Retrieval Baseline Comparison

| Config | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Mean Latency |
|--------|----------|----------|----------|-----------|-----|--------------|
| raw | 46.2% | 69.2% | 69.2% | 69.2% | 0.5556 | 37.100ms |
| expanded | 33.3% | 56.4% | 56.4% | 56.4% | 0.4274 | 48.088ms |
| entity_appended | 46.2% | 66.7% | 66.7% | 66.7% | 0.5470 | 33.864ms |
| expanded_plus_entities | 30.8% | 53.8% | 53.8% | 53.8% | 0.4060 | 33.691ms |

## Recommendation

**Best Recall@5:** raw (69.2%)
**Best MRR:** raw (0.5556)

**Recommendation:** Keep `raw` configuration (negligible improvement from expansion).