package tiktoken

import (
	_ "embed"
	"fmt"
)

//go:embed assets/qwen4/tiktoken.model
var qwen4Model string

// From Qwen/Qwen4-35B-A3B's tokenization_qwen4.py. Combining marks are
// part of letter runs, and numbers are split one digit at a time.
const qwen4Pattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

// Qwen4 tokenizes ordinary UTF-8 text with the Qwen4-35B-A3B vocabulary.
type Qwen4 struct {
	bpe *CoreBPE
}

// NewQwen4 constructs a reusable offline tokenizer from the bundled Qwen4 assets.
func NewQwen4() (*Qwen4, error) {
	ranks, err := parseTiktokenBPE(qwen4Model)
	if err != nil {
		return nil, fmt.Errorf("read embedded Qwen4 ranks: %w", err)
	}
	bpe, err := NewCoreBPE(ranks, nil, qwen4Pattern)
	if err != nil {
		return nil, fmt.Errorf("initialize Qwen4 tokenizer: %w", err)
	}
	return &Qwen4{bpe: bpe}, nil
}

// EncodeOrdinary returns Qwen4 token IDs. Special-token spellings are literal text.
func (q *Qwen4) EncodeOrdinary(text string) []int { return q.bpe.encodeOrdinaryNative(text) }

// Count returns the number of Qwen4 tokens in ordinary text.
func (q *Qwen4) Count(text string) int { return len(q.EncodeOrdinary(text)) }

// EstimateQwen35And38Conservative estimates ordinary Qwen3.5/Qwen3.8 reasoning
// consumption as ceil(Qwen4 count * 401/400). This provisional estimate can
// undercount text with a high concentration of divergent merges.
func (q *Qwen4) EstimateQwen35And38Conservative(text string) int {
	n := q.Count(text)
	extra := n / 400
	if n%400 != 0 {
		extra++
	}
	return n + extra
}
