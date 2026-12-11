# Qwen ordinary reasoning text

Qwen4 uses the complete 248,044 mergeable byte ranks and the pretokenization
pattern from Qwen/Qwen4-35B-A3B revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. The embedded file retains the
original line endings. SHA-256 is
`0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`.
The original [rank file](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tiktoken.model),
[pattern](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenization_qwen4.py)
and [asset license](../assets/qwen4/LICENSE) identify the source.

The counting contract covers ordinary UTF-8 text exactly as received. Chat
templates, structural tokens and provider accounting are outside its scope.
All 454 qualification inputs matched the Qwen4 reference token sequences,
including code, JSON, identifiers, punctuation, Unicode and 72 inputs of
at least 2,000 tokens. The references were the official Python ordinary
encoder and llama.cpp with the local Qwen4-35B-A3B GGUF. Each UTF-8 input was
verified against its retained SHA-256 digest. The corpus JSONL SHA-256 is
`cc01bc6bff246902078dd553ce7ea6a49f17013711255f79f5ba3d7505679235`.

## Provisional Qwen3.5 / Qwen3.8 estimate

`EstimateQwen35And38Conservative` returns the Qwen4 count multiplied by
401/400, rounded up once per input. The estimator is non-exact and supplies
no upper-bound guarantee. The Qwen3 reference tokenizers can split a byte
sequence that maps directly to a single Qwen4 token. The Qwen3.8 INT4 JSON
tokenizer also applies NFC normalization and its own Unicode pattern.

The unscaled count covered all 72 original long inputs. To measure a known
source of deficits, we appended each of the 208 previously qualified tokenizer
probes in turn, as one JSON-quoted string on a new line, to the shortest long
mixed reasoning sample (2,048 Qwen4 tokens). The largest measured ratio across
the Qwen3.5 GGUF, Qwen3.8 GGUF and Qwen3.8 INT4 JSON references was 2,057/2,052.
Rounding this ratio upward to the next hundredth of a percentage point gives
100.25%. This calibration represents reasoning that quotes an isolated
divergent term. The probes were also appended in rotation to the 72 long
texts. Underestimates in that cross-check fell from 135/208 to 0/208 for
each GGUF and from 115/208 to 0/208 for the JSON reference.

| Evaluation | Worst deficit, tokens | Mean excess, tokens | Largest excess, tokens |
| --- | ---: | ---: | ---: |
| 454 original texts, either Qwen3 GGUF | 0 | 3.58 | 43 |
| 454 original texts, Qwen3.8 JSON | 0 | 5.33 | 143 |
| 72 original long texts, either GGUF | 0 | 15.60 | 43 |
| 72 original long texts, JSON | 0 | 25.18 | 143 |

Every original input was overestimated after scaling. On the 208 isolated
probes the worst residual deficit was 4 tokens for the GGUFs and 6 for JSON.
As a concentration stress test, joining the probe list repeated eight times
with newlines gave 3,471 Qwen4 tokens and an estimate of 3,480. The two GGUFs
counted 6,983 tokens and JSON counted 7,111, leaving deficits of 3,503 and
3,631. These targeted probes characterize failure modes, not their frequency.
