# Ebocs on SimpleQA, seed 43: the pilot changed the model order (27 November 2026)

Saved before seed 43 was run again, for comparison. `result.json` and `run_log.jsonl` are unchanged copies.

## The model order was changed, which may have affected this run

This run used Ebocs 0.1.0, whose pilot measured real costs and could reorder the models. It moved DeepSeek after GPT for all four agents.

| | Order, first to last |
|---|---|
| Intended (today's `MODEL_RANKING`, also the order seeds 42 and 44 ran in) | Qwen, Haiku, DeepSeek, GPT |
| This run | Qwen, Haiku, **GPT, DeepSeek** |

How it can have mattered:

- **DeepSeek was treated as the step above GPT.** 5 of the 21 tests tried it as an upgrade from GPT, in one agent or together with another.
- **GPT came before DeepSeek.** In the intended order DeepSeek comes before GPT, so the climb in this run followed a different path than seeds 42 and 44 could take.
- **Measured costs also weighed the upgrades**, in place of list prices, and the pilot calls counted towards the budget.

The pilot measured DeepSeek on the generator at 2,349 millionths of a dollar a call (8.5 times what its list price predicts) and GPT at 1,926 (0.9 times).

Expected cost per call the run ended with, in millionths of a dollar (measured where the combination ran, else estimated):

| Agent | Qwen | Haiku | DeepSeek | GPT |
|---|---|---|---|---|
| analyst | 10 | 55 | 219 | 594 |
| generator | 29 | 280 | 1,579 | 1,968 |
| verifier | 35 | 323 | 953 | 1,425 |
| formatter | 5 | 17 | 82 | 246 |

## Other differences from a run made after 27 November 2026

- The load estimator was told the models were listed cheapest first; it is now told they are ranked weakest first.
- Load estimates are drawn again, and the model's answers vary between calls.

## The run

| | |
|---|---|
| Queries | 120 (valid split) |
| Billed | $1.8686 (search $1.7685, load estimate $0.1001) |
| Duration | 22.1 minutes |
| Stopped | every configuration tried from the best one |
| Tests | 21, 18 configurations measured on all queries |
| Most accurate | 57.5% at $0.00256 a query: analyst=GPT, generator=GPT, verifier=Qwen, formatter=Qwen |
| Cheapest at or above 99% of the reference (57.75%) | none reached it |
| Run id | simpleqa-14e0de13e3acedf2 |
| Pipeline version | simpleqa-68b3be5b712d |
| Ebocs code | version 0.1.0, before the pilot was removed (the code in commit 121ec6b of the Ebocs repository) |
