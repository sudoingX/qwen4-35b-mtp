# Apple M5 Pro 48GB (llama.cpp, Metal)

n-max sweep, same model and window as the README row, median of 5 runs each (tok/s, drafts accepted):

| n-max | tok/s | accepted |
|---|---|---|
| off | 62.9 | n/a |
| 1 | 77.1 | 94% |
| 2 | 80.2 | 76% |
| 3 | 70.7 | 56% |

n-max 2 is best here too, as on the RTX 3090 and the RTX 5090 laptop, and n-max 3 is slower than both 1 and 2. Decode gain at n-max 2 is +27%.

Not measured: deeper windows, quantized KV cache, other quants.
