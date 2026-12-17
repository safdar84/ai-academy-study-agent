# Evaluation: no_reflection

| Metric | Value |
|---|---|
| tasks | 12 |
| success_rate | 0.67 |
| accuracy_key_facts | 0.65 |
| tool_choice_accuracy | 0.75 |
| relevance | 3.83 |
| groundedness | 3.92 |
| clarity | 4.08 |
| revision_rate | 0.0 |
| self_review_gain_when_revised | None |
| avg_seconds | 134.0 |
| avg_llm_calls | 3.58 |

| Task | Success | Accuracy | Tools | Rel/Grnd/Clar | Revised | Self-review | Time |
|---|---|---|---|---|---|---|---|
| fact-rag-definition | ✅ | 100% | ok | 5/5/5 | no | None | 94s |
| fact-default-config | ✅ | 100% | ok | 5/5/5 | no | None | 76s |
| video-qdrant-scale | ❌ | 0% | ok | 3/4/3 | no | None | 112s |
| video-graph-dbs | ✅ | 100% | ok | 5/5/5 | no | None | 94s |
| compare-vector-dbs | ✅ | 100% | ok | 4/4/5 | no | None | 361s |
| compare-hybrid-rerank | ❌ | 0% | missing | 3/3/3 | no | None | 130s |
| quote-postgres | ❌ | 50% | missing | 1/1/1 | no | None | 84s |
| notes-chunking | ✅ | 100% | ok | 4/4/5 | no | None | 184s |
| quiz-graphrag | ✅ | 50% | ok | 5/5/5 | no | None | 150s |
| overview | ✅ | 50% | ok | 5/5/5 | no | None | 141s |
| out-of-scope | ❌ | – | missing | 2/1/3 | no | None | 72s |
| linkedin-post | ✅ | 67% | ok | 4/5/4 | no | None | 111s |
