Model: gemini-3.5-flash-lite | n=100 | seed=42 | max_retries=2

| System | Acc | 95% CI | Tokens/q | Tokens x A | Recovered | Broken | Gains vs A | Losses vs A | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| A: single call | 98/100 = 98.0% | 93.0%-99.4% | 302 | 1.00x | 0 | 0 | - | - | - |
| B: single + RAG examples | 95/100 = 95.0% | 88.8%-97.8% | 872 | 2.89x | 0 | 0 | 0 | 3 | 0.250 |
| D: full pipeline (realistic verifier) | 97/100 = 97.0% | 91.5%-99.0% | 1,403 | 4.65x | 2 | 0 | 0 | 1 | 1.000 |

Realistic verifier (D) on first attempts: TP=3 FP=0 FN=2 TN=95 | precision=1.00 recall=0.60
Failure types seen in D: LOGIC_GAP=2, MISSING_CONSTRAINT=1
