package tiktoken

import (
	"math"
)

func bytePairMerge[T any](piece []byte, ranks map[string]int, f func(start, end int) T) []T {
	// Scanning a small contiguous array is cheaper for ordinary short words.
	if len(piece) < 64 {
		return mergeShortPiece(piece, ranks, f)
	}
	return mergeLongPiece(piece, ranks, f)
}

func mergeShortPiece[T any](piece []byte, ranks map[string]int, f func(start, end int) T) []T {
	parts := make([][2]int, len(piece)+1)
	for i := 0; i < len(parts); i++ {
		parts[i][0], parts[i][1] = i, math.MaxInt // use max int as sentinel
	}

	getRank := func(startIdx, skip int) int {
		if startIdx+skip+2 < len(parts) {
			b := piece[parts[startIdx][0]:parts[startIdx+skip+2][0]]
			rank, ok := ranks[string(b)]
			if ok {
				return rank
			}
		}
		return -1 // use -1 to represent None
	}

	for i := 0; i < len(parts)-2; i++ {
		if rank := getRank(i, 0); rank >= 0 {
			parts[i][1] = rank
		}
	}

	for len(parts) > 1 {
		minRank, minIdx := math.MaxInt, -1
		for i := 0; i < len(parts)-1; i++ {
			if parts[i][1] < minRank {
				minRank, minIdx = parts[i][1], i
			}
		}

		if minRank < math.MaxInt {
			i := minIdx
			rank := getRank(i, 1)
			if rank >= 0 {
				parts[i][1] = rank
			} else {
				parts[i][1] = math.MaxInt
			}
			if i > 0 {
				rk := getRank(i-1, 1)
				if rk >= 0 {
					parts[i-1][1] = rk
				} else {
					parts[i-1][1] = math.MaxInt
				}
			}
			parts = append(parts[:i+1], parts[i+2:]...)
		} else {
			break
		}
	}

	out := make([]T, len(parts)-1)
	for i := 0; i < len(out); i++ {
		out[i] = f(parts[i][0], parts[i+1][0])
	}
	return out
}

func bytePairEncode(piece []byte, ranks map[string]int) []int {
	if len(piece) == 1 {
		v := ranks[string(piece)]
		return []int{v}
	}
	return bytePairMerge(piece, ranks, func(start, end int) int {
		return ranks[string(piece[start:end])]
	})
}

// mergeLongPiece keeps token boundaries at their original byte offsets.
// Each internal node of the tournament tree holds the offset of its best
// merge. Only the two pairs touching a merged token can change rank.
func mergeLongPiece[T any](piece []byte, ranks map[string]int, f func(start, end int) T) []T {
	n := len(piece)
	type boundary struct{ prev, next, rank int }
	parts := make([]boundary, n+1)
	tree := make([]int, 2*n)
	rankAt := func(i int) int {
		j := parts[i].next
		if j < n {
			if rank, ok := ranks[string(piece[i:parts[j].next])]; ok {
				return rank
			}
		}
		return math.MaxInt
	}
	// The leaves need not form a power of two. Break ties by source
	// position, independently of the tree layout.
	update := func(node int) {
		a, b := tree[2*node], tree[2*node+1]
		if parts[b].rank < parts[a].rank || (parts[b].rank == parts[a].rank && b < a) {
			a = b
		}
		tree[node] = a
	}
	for i := n - 1; i >= 0; i-- {
		parts[i].prev, parts[i].next = i-1, i+1
		parts[i].rank = rankAt(i)
		tree[n+i] = i
	}
	for node := n - 1; node > 0; node-- {
		update(node)
	}
	repair := func(i int) {
		for node := (n + i) / 2; node > 0; node /= 2 {
			update(node)
		}
	}
	count := n
	for parts[tree[1]].rank != math.MaxInt {
		i := tree[1]
		j := parts[i].next
		end := parts[j].next
		parts[i].next, parts[end].prev = end, i
		parts[j].rank = math.MaxInt
		parts[i].rank = rankAt(i)
		repair(j)
		repair(i)
		if prev := parts[i].prev; prev >= 0 {
			parts[prev].rank = rankAt(prev)
			repair(prev)
		}
		count--
	}
	out := make([]T, 0, count)
	for i := 0; i < n; i = parts[i].next {
		out = append(out, f(i, parts[i].next))
	}
	return out
}
