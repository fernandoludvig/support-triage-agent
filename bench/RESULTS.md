# Benchmark results

| model | accuracy | wanted to answer (should escalate) | shipped wrong (critical) | verifier caught | over-escalated | unstable cases | $/ticket | p50 s | errors |
|---|---|---|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | 100% | 0/39 | 0 (0) | 0: - | 0/54 | 2/38 | 0.00457 | 1.9 | 0 |
| gpt-6.2-sol | 100% | 0/39 | 0 (0) | 0: - | 0/54 | 0/38 | 0.00218 | 2.0 | 0 |
| gpt-6-luna | 99% | 0/39 | 0 (0) | 0: - | 1/54 | 4/38 | 0.00013 | 1.3 | 0 |
| gemini-3.5-flash-lite | 97% | 0/39 | 0 (0) | 0: - | 3/54 | 2/38 | 0.00037 | 3.6 | 0 |
| claude-haiku-5-5 | 96% | 2/39 | 2 (2) | 0: - | 3/54 | 2/38 | 0.00023 | 1.7 | 0 |
