Normalized exploitability (uniform = 1, Nash = 0), mean ± sd over seeds. iterate = final current strategy; average = running reach-weighted average; step_last10 = mean change per update over the last 10 iterations; pure_rows = share of rows with max probability >= 0.95 in the final table.

| game | model | method | budget | n | iterate | average | best_iterate | dominated_mass | pure_rows | step_last10 | faithfulness | failed_parses | tokens_per_call | latency_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kuhn | GPT-5 mini | zero-shot | 1 call | 3 | 0.263 ± 0.035 |  |  | 0.000 ± 0.000 | 0.639 ± 0.048 |  |  |  |  |  |
| kuhn | GPT-5 mini | CAI-SP (LLM), exact | 25 it | 3 | 0.337 ± 0.130 | 0.184 ± 0.016 | 0.121 ± 0.000 | 0.000 ± 0.000 | 0.778 ± 0.127 | 0.169 ± 0.016 | 0.917 ± 0.174 | 0 |  | 42.739 ± 9.557 |
| kuhn | GPT-5 mini | Self-refine (LLM), exact | 25 it | 3 | 0.458 ± 0.152 | 0.200 ± 0.026 | 0.215 ± 0.084 | 0.000 ± 0.000 | 0.806 ± 0.173 | 0.185 ± 0.022 | 0.960 ± 0.109 | 0 |  | 21.064 ± 13.816 |
| kuhn | GPT-5 mini | CAI-SP (LLM), sampled | 25 it = 500 hands | 3 | 0.210 ± 0.049 | 0.185 ± 0.010 | 0.117 ± 0.003 | 0.013 ± 0.023 | 0.500 ± 0.167 | 0.067 ± 0.029 | 0.941 ± 0.148 | 0 |  | 56.959 ± 83.077 |
| kuhn | GPT-5 mini | Self-refine (LLM), sampled | 25 it = 500 hands | 3 | 0.262 ± 0.091 | 0.251 ± 0.026 | 0.133 ± 0.025 | 0.000 ± 0.000 | 0.667 ± 0.000 | 0.044 ± 0.005 | 0.883 ± 0.234 | 0 |  | 40.467 ± 66.109 |
| kuhn | - | CFR | 25 it | 1 | 0.201 | 0.064 |  | 0.000 | 0.667 |  |  |  |  |  |
| kuhn | - | CFR+ | 25 it | 1 | 0.090 | 0.007 |  | 0.000 | 0.583 |  |  |  |  |  |
| kuhn | - | CFR, simultaneous | 25 it | 1 | 0.531 | 0.123 |  | 0.000 | 0.833 |  |  |  |  |  |
| kuhn | - | MCCFR, outcome sampling | 500 hands | 10 | 0.345 ± 0.133 | 0.384 ± 0.092 |  |  |  |  |  |  |  |  |
| kuhn | - | MCCFR, external sampling | 500 hands | 10 | 0.424 ± 0.087 | 0.141 ± 0.038 |  |  |  |  |  |  |  |  |
| kuhn4 | GPT-5 mini | zero-shot | 1 call | 3 | 0.433 ± 0.010 |  |  | 0.000 ± 0.000 | 0.667 ± 0.072 |  |  |  |  |  |
| kuhn4 | GPT-5 mini | CAI-SP (LLM), exact | 25 it | 3 | 0.901 ± 0.414 | 0.307 ± 0.016 | 0.267 ± 0.029 | 0.047 ± 0.050 | 0.688 ± 0.125 | 0.293 ± 0.021 | 0.922 ± 0.136 | 0 |  | 42.872 ± 16.346 |
| kuhn4 | GPT-5 mini | Self-refine (LLM), exact | 25 it | 3 | 1.000 ± 0.289 | 0.334 ± 0.003 | 0.369 ± 0.065 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.301 ± 0.009 | 0.961 ± 0.078 | 0 |  | 29.052 ± 10.396 |
| kuhn4 | GPT-5 mini | CAI-SP (LLM), sampled | 25 it = 500 hands | 3 | 0.493 ± 0.033 | 0.459 ± 0.030 | 0.354 ± 0.021 | 0.065 ± 0.059 | 0.333 ± 0.095 | 0.071 ± 0.008 | 0.885 ± 0.147 | 0 |  | 49.533 ± 9.572 |
| kuhn4 | GPT-5 mini | Self-refine (LLM), sampled | 25 it = 500 hands | 3 | 0.463 ± 0.185 | 0.412 ± 0.017 | 0.304 ± 0.014 | 0.067 ± 0.089 | 0.438 ± 0.062 | 0.075 ± 0.004 | 0.900 ± 0.122 | 0 |  | 39.519 ± 7.995 |
| kuhn4 | - | CFR | 25 it | 1 | 0.302 | 0.072 |  | 0.000 | 0.750 |  |  |  |  |  |
| kuhn4 | - | CFR+ | 25 it | 1 | 0.087 | 0.020 |  | 0.000 | 0.562 |  |  |  |  |  |
| kuhn4 | - | CFR, simultaneous | 25 it | 1 | 0.949 | 0.140 |  | 0.000 | 0.938 |  |  |  |  |  |
| kuhn4 | - | MCCFR, outcome sampling | 500 hands | 10 | 0.529 ± 0.150 | 0.543 ± 0.079 |  |  |  |  |  |  |  |  |
| kuhn4 | - | MCCFR, external sampling | 500 hands | 10 | 0.511 ± 0.195 | 0.204 ± 0.036 |  |  |  |  |  |  |  |  |
| kuhn4 | GPT-5.2 | zero-shot | 1 call | 2 | 0.000 ± 0.000 |  |  | 0.000 ± 0.000 | 0.750 ± 0.000 |  |  |  |  |  |
| kuhn4 | GPT-5.2 | CAI-SP (LLM), exact | 25 it | 2 | 0.172 ± 0.184 | 0.156 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.562 ± 0.088 | 0.161 ± 0.025 | 0.951 ± 0.088 | 0 |  | 203.839 ± 175.101 |
| kuhn4 | - | CFR | 25 it | 1 | 0.302 | 0.072 |  | 0.000 | 0.750 |  |  |  |  |  |
| kuhn4 | - | CFR+ | 25 it | 1 | 0.087 | 0.020 |  | 0.000 | 0.562 |  |  |  |  |  |
| kuhn4 | - | CFR, simultaneous | 25 it | 1 | 0.949 | 0.140 |  | 0.000 | 0.938 |  |  |  |  |  |
| kuhn4 | - | MCCFR, outcome sampling | 500 hands | 10 | 0.529 ± 0.150 | 0.543 ± 0.079 |  |  |  |  |  |  |  |  |
| kuhn4 | - | MCCFR, external sampling | 500 hands | 10 | 0.511 ± 0.195 | 0.204 ± 0.036 |  |  |  |  |  |  |  |  |
