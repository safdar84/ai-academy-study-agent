# Evaluation: reflection

| Metric | Value |
|---|---|
| tasks | 12 |
| success_rate | 0.67 |
| accuracy_key_facts | 0.62 |
| tool_choice_accuracy | 0.92 |
| relevance | 3.83 |
| groundedness | 4.25 |
| clarity | 4.42 |
| revision_rate | 0.58 |
| self_review_gain_when_revised | 0.57 |
| avg_seconds | 259.87 |
| avg_llm_calls | 5.83 |

| Task | Success | Accuracy | Tools | Rel/Grnd/Clar | Revised | Self-review | Time |
|---|---|---|---|---|---|---|---|
| fact-rag-definition | ✅ | 67% | ok | 3/3/4 | no | 5 | 161s |
| fact-default-config | ✅ | 100% | ok | 5/5/5 | no | 5 | 113s |
| video-qdrant-scale | ❌ | 0% | ok | 3/4/4 | yes | 3→3 | 247s |
| video-graph-dbs | ✅ | 100% | ok | 5/5/5 | no | 5 | 141s |
| compare-vector-dbs | ✅ | 67% | ok | 4/4/5 | yes | 3→3 | 289s |
| compare-hybrid-rerank | ❌ | 33% | ok | 4/5/4 | no | 4 | 363s |
| quote-postgres | ✅ | 50% | ok | 1/5/5 | yes | 1→1 | 236s |
| notes-chunking | ❌ | 100% | missing | 5/5/5 | yes | 3→3 | 271s |
| quiz-graphrag | ✅ | 50% | ok | 5/5/5 | yes | 3→5 | 290s |
| overview | ✅ | 50% | ok | 4/4/4 | yes | 1→3 | 391s |
| out-of-scope | ❌ | – | ok | 2/1/2 | yes | 1→1 | 451s |
| linkedin-post | ✅ | 67% | ok | 5/5/5 | no | 5 | 166s |
