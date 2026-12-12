package tiktoken

import (
	"math/rand"
	"reflect"
	"strings"
	"testing"
)

func TestLongHomogeneousPiece(t *testing.T) {
	// Every equal-rank tie must merge the leftmost pair, including the tail.
	ranks := map[string]int{"x": 0, "xx": 1, "xxxx": 2, "xxxxxxxx": 3}
	for _, n := range []int{100639, 1<<20 + 7} {
		got := bytePairEncode([]byte(strings.Repeat("x", n)), ranks)
		if len(got) != n/8+3 {
			t.Fatalf("%d bytes produced %d tokens", n, len(got))
		}
		for i, id := range got[:n/8] {
			if id != 3 {
				t.Fatalf("token %d = %d, want 3", i, id)
			}
		}
		if tail := got[n/8:]; !reflect.DeepEqual(tail, []int{2, 1, 0}) {
			t.Fatalf("tail %v", tail)
		}
	}
}

func BenchmarkHomogeneousPiece(b *testing.B) {
	ranks := map[string]int{"x": 0, "xx": 1, "xxxx": 2, "xxxxxxxx": 3}
	piece := []byte(strings.Repeat("x", 100639))
	b.SetBytes(int64(len(piece)))
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		bytePairEncode(piece, ranks)
	}
}

// Compare every boundary with the scan implementation, including equal
// ranks, new lower-ranked neighbors, missing pairs and uneven tree sizes.
func TestLongMergeMatchesScan(t *testing.T) {
	rng := rand.New(rand.NewSource(35))
	for i := 0; i < 300; i++ {
		piece := make([]byte, 64+rng.Intn(512))
		for k := range piece {
			piece[k] = byte(rng.Intn(4))
		}
		ranks := map[string]int{}
		for k := range piece {
			for w := 2; w <= 8 && k+w <= len(piece); w++ {
				if rng.Intn(3) != 0 {
					ranks[string(piece[k:k+w])] = rng.Intn(50)
				}
			}
		}
		bounds := func(start, end int) [2]int { return [2]int{start, end} }
		got, want := bytePairMerge(piece, ranks, bounds), mergeShortPiece(piece, ranks, bounds)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("different boundaries for trial %d: %v, want %v", i, got, want)
		}
	}
}
