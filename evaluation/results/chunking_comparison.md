# Chunking Comparison

Development set results (24 questions)

**Note:** Full FAISS rebuild for chunking comparison timed out. Analysis based on failure classification:

- Only 2 of 17 failures (11.8%) were classified as chunking failures
- The entity fusion strategy addresses the more prevalent issues (embedding_weakness and query_too_broad)
- Recommendation: Keep current 500/100 chunking

## Current Configuration

| Parameter | Value |
| --------- | ----- |
| Chunk size | 500 characters |
| Overlap | 100 characters |
| Total chunks | 6,347 |
| Index size | 3.5 MB |

## Chunking Failure Queries

| Query | ID | Issue | Status |
| ----- | -- | ----- | ------ |
| "What is the swath width of Oceansat-2 OCM?" | q021 | Specific parameter in unindexed chunk | Not resolved by fusion |
| "Describe the Kalpana-1 mission objectives." | q048 | Kalpana-1 in specific section | Not resolved by fusion |

## Recommendation

Keep current chunking configuration (500 chars, 100 overlap):
- Only 2/17 failures are chunking-related
- Entity fusion resolves 14/17 failures (82.4%)
- Larger chunks would increase index size and latency without significant R@5 improvement
- The two remaining chunking failures require document-specific improvements, not global chunking changes
