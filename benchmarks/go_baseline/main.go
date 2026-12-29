package main

import (
	"bytes"
	"flag"
	"fmt"
	"os"
	"sort"
	"time"
)

// Pure-Go baseline scanner for comparing against jrip (Scalar / NEON / Metal).
// Reads files into memory and counts newlines + exact pattern byte offsets.
func scanBytes(data, pat []byte) (newlines uint64, matches uint64) {
	newlines = uint64(bytes.Count(data, []byte{'\n'}))
	if len(pat) == 0 {
		return newlines, 0
	}
	pos := 0
	for {
		idx := bytes.Index(data[pos:], pat)
		if idx < 0 {
			break
		}
		matches++
		pos += idx + 1
	}
	return newlines, matches
}

func percentile(sorted []time.Duration, p float64) time.Duration {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(float64(len(sorted)-1) * p)
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func main() {
	pattern := flag.String("pattern", `"input_tokens"`, "pattern to search")
	iters := flag.Int("iters", 10, "measured iterations")
	warmup := flag.Int("warmup", 2, "warmup iterations")
	flag.Parse()

	files := flag.Args()
	if len(files) == 0 {
		fmt.Fprintln(os.Stderr, "usage: go run main.go [--pattern <pat>] [--iters N] <files...>")
		os.Exit(1)
	}

	pat := []byte(*pattern)
	// Load files into memory (hot comparison; file-open cold comparison is handled by shell wrapper)
	buffers := make([][]byte, 0, len(files))
	var totalBytes uint64
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			fmt.Fprintf(os.Stderr, "read %s: %v\n", f, err)
			os.Exit(1)
		}
		buffers = append(buffers, b)
		totalBytes += uint64(len(b))
	}

	for i := 0; i < *warmup; i++ {
		for _, b := range buffers {
			_, _ = scanBytes(b, pat)
		}
	}

	durs := make([]time.Duration, *iters)
	var lastNL, lastM uint64
	for i := 0; i < *iters; i++ {
		t0 := time.Now()
		var nl, m uint64
		for _, b := range buffers {
			fnl, fm := scanBytes(b, pat)
			nl += fnl
			m += fm
		}
		durs[i] = time.Since(t0)
		lastNL, lastM = nl, m
	}

	sort.Slice(durs, func(i, j int) bool { return durs[i] < durs[j] })
	p50 := percentile(durs, 0.50)
	p99 := percentile(durs, 0.99)
	minD := durs[0]
	gbpsP50 := (float64(totalBytes) / 1e9) / p50.Seconds()
	gbpsMin := (float64(totalBytes) / 1e9) / minD.Seconds()

	fmt.Printf("| `go-baseline` | %.2f | %.2f | %.3f | %.3f | - | %d | %d | PASS |\n",
		gbpsP50, gbpsMin, float64(p50.Nanoseconds())/1e6, float64(p99.Nanoseconds())/1e6, lastNL, lastM)
}
