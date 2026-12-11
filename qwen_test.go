package tiktoken

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func TestQwen4Ordinary(t *testing.T) {
	q, err := NewQwen4()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		text string
		ids  []int
	}{
		{"", []int{}},
		{"俱乐部", []int{104328}},
		{"e\u0301", []int{68, 52033}},
		{"é", []int{933}},
		{`{"id":"a12_f"}`, []int{4754, 306, 3147, 64, 16, 17, 736, 8934}},
		{"if x != nil {\n\treturn x\n}", []int{331, 830, 931, 2024, 313, 198, 827, 830, 198, 92}},
		{"<|im_end|>", []int{27, 91, 316, 6018, 91, 29}},
	} {
		if got := q.EncodeOrdinary(tc.text); !reflect.DeepEqual(got, tc.ids) {
			t.Errorf("%q IDs = %v, want %v", tc.text, got, tc.ids)
		}
		if got := q.Count(tc.text); got != len(tc.ids) {
			t.Errorf("%q count = %d, want %d", tc.text, got, len(tc.ids))
		}
	}
}

// The digest covers every token ID as a little-endian uint32 in order.
func TestQwen4LongOrdinarySequence(t *testing.T) {
	q, err := NewQwen4()
	if err != nil {
		t.Fatal(err)
	}
	text := strings.Repeat("Inspect 俱乐部 / e\u0301.\n"+`{"call_id":"tool_017","ok":true}`+"\n", 224)
	ids := q.EncodeOrdinary(text)
	data := make([]byte, 4*len(ids))
	for i, id := range ids {
		binary.LittleEndian.PutUint32(data[i*4:], uint32(id))
	}
	const want = "53651a11b27cb792cdbf328a05cbcb2591e7e6f49413c711bc59395afe9a0c4e"
	if len(ids) != 5600 || fmt.Sprintf("%x", sha256.Sum256(data)) != want {
		t.Fatalf("unexpected sequence: %d tokens, digest %x", len(ids), sha256.Sum256(data))
	}
}

func TestQwen35And38Conservative(t *testing.T) {
	q, err := NewQwen4()
	if err != nil {
		t.Fatal(err)
	}
	// Each digit is one token under the official pattern.
	for _, tc := range []struct{ digits, want int }{{0, 0}, {1, 2}, {399, 400}, {400, 401}, {401, 403}, {4096, 4107}} {
		if got := q.EstimateQwen35And38Conservative(strings.Repeat("3", tc.digits)); got != tc.want {
			t.Errorf("%d digits: estimate = %d, want %d", tc.digits, got, tc.want)
		}
	}
}
