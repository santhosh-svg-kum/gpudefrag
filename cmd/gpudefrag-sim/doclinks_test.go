package main

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

var mdLink = regexp.MustCompile(`\]\(([^)\s]+)(?:\s+"[^"]*")?\)`)

// brokenLinks returns the relative links in md (a file at path dir/name) whose
// target does not exist. URLs, mailto: and pure #anchors are ignored; a
// #fragment on a file link is stripped before the existence check.
func brokenLinks(dir, md string) []string {
	var bad []string
	for _, m := range mdLink.FindAllStringSubmatch(md, -1) {
		l := m[1]
		if strings.Contains(l, "://") || strings.HasPrefix(l, "mailto:") || strings.HasPrefix(l, "#") {
			continue
		}
		if i := strings.IndexByte(l, '#'); i >= 0 {
			l = l[:i]
		}
		if _, err := os.Stat(filepath.Join(dir, l)); err != nil {
			bad = append(bad, m[1])
		}
	}
	return bad
}

func TestBrokenLinksHelper(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "ok.md"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	md := "[a](ok.md) [b](ok.md#sec) [c](missing.md) [d](https://x.io/y) [e](#top) [f](gone/x.md#h \"title\")"
	got := brokenLinks(dir, md)
	if len(got) != 2 || got[0] != "missing.md" || got[1] != "gone/x.md#h" {
		t.Fatalf("got %v", got)
	}
}

// TestDocLinksResolve fails when a relative link in README.md or any
// markdown file under docs/ points at a file that does not exist.
func TestDocLinksResolve(t *testing.T) {
	root := "../.."
	files := []string{filepath.Join(root, "README.md")}
	err := filepath.WalkDir(filepath.Join(root, "docs"), func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() && strings.HasSuffix(p, ".md") {
			files = append(files, p)
		}
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(files) < 3 {
		t.Fatalf("found only %d markdown files; walk is stale", len(files))
	}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		for _, l := range brokenLinks(filepath.Dir(f), string(b)) {
			t.Errorf("%s: broken link %q", f, l)
		}
	}
}
