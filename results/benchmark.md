| | FP32 | INT8 |
|---|---:|---:|
| Model file | 3,743,292 B | 1,013,308 B (3.69x smaller) |
| Speed (forward passes/s, 1 thread) | 3,331 | 11,306 (3.39x) |
| Held-out perplexity | 6.539 | 6.545 (+0.09%) |
| Held-out next-token top-1 | 55.31% | 55.27% |

- Held-out set: 1,345 stories, 343,564 predicted tokens, windows of 128.
- NumPy float model on the same windows: perplexity 6.538 (C FP32: 6.539).
- Greedy, 40 tokens from 50 held-out story openings: INT8 output identical to FP32
  for 11/50 prompts; on average the first 25.9 tokens agree.
- Speed: median of 3 runs over 20,000 tokens, average context 64 tokens.
  Intel Core Ultra 5 245KF, zig cc 0.17.1 (clang) -O2, Windows.
