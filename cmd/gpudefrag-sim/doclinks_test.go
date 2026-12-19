package main

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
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
		frag := ""
		if i := strings.IndexByte(l, '#'); i >= 0 {
			l, frag = l[:i], l[i+1:]
		}
		target := filepath.Join(dir, l)
		if _, err := os.Stat(target); err != nil {
			bad = append(bad, m[1])
			continue
		}
		if frag != "" && strings.HasSuffix(l, ".md") {
			b, err := os.ReadFile(target)
			if err != nil || !hasAnchor(string(b), frag) {
				bad = append(bad, m[1])
			}
		}
	}
	return bad
}

var (
	mdHeading = regexp.MustCompile(`^ {0,3}#{1,6}[ \t]+(.*?)[ \t#]*$`)
	slugDrop  = regexp.MustCompile(`[^\p{L}\p{N}\p{M}_\- ]`)
)

// slugify applies GitHub's heading-anchor rules: lowercase, drop everything
// except letters, digits, underscores, hyphens and spaces, then spaces to
// hyphens. Inline markup characters (backticks, asterisks) vanish with the
// punctuation drop.
func slugify(h string) string {
	h = strings.ToLower(strings.TrimSpace(h))
	h = slugDrop.ReplaceAllString(h, "")
	return strings.ReplaceAll(h, " ", "-")
}

// anchors returns the anchor ids of the headings in md, skipping fenced code
// blocks. Duplicate headings get -1, -2, ... suffixes as on GitHub.
func anchors(md string) map[string]bool {
	out := map[string]bool{}
	seen := map[string]int{}
	fence := false
	for _, line := range strings.Split(md, "\n") {
		if strings.HasPrefix(strings.TrimSpace(line), "```") || strings.HasPrefix(strings.TrimSpace(line), "~~~") {
			fence = !fence
			continue
		}
		if fence {
			continue
		}
		m := mdHeading.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		s := slugify(m[1])
		if n := seen[s]; n > 0 {
			out[s+"-"+strconv.Itoa(n)] = true
		} else {
			out[s] = true
		}
		seen[s]++
	}
	return out
}

func hasAnchor(md, frag string) bool { return anchors(md)[strings.ToLower(frag)] }

func TestSlugify(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"Known simplifications", "known-simplifications"},
		{"2. FGD warm start", "2-fgd-warm-start"},
		{"The `-restart` flag", "the--restart-flag"},
		{"Why  two spaces?", "why--two-spaces"},
		{"Snake_case & Co.", "snake_case--co"},
		{"Ünïcode Ünder", "ünïcode-ünder"},
	} {
		if got := slugify(c.in); got != c.want {
			t.Errorf("slugify(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestAnchors(t *testing.T) {
	md := "# Top\n```\n# not a heading\n```\n## Dup\n## Dup\n### Trailing hashes ###\n"
	a := anchors(md)
	for _, w := range []string{"top", "dup", "dup-1", "trailing-hashes"} {
		if !a[w] {
			t.Errorf("missing anchor %q in %v", w, a)
		}
	}
	if a["not-a-heading"] {
		t.Error("fenced line treated as heading")
	}
}

func TestBrokenLinksAnchors(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "a.md"), []byte("# Real heading\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got := brokenLinks(dir, "[ok](a.md#real-heading) [bad](a.md#nope)")
	if len(got) != 1 || got[0] != "a.md#nope" {
		t.Fatalf("got %v", got)
	}
}

func TestBrokenLinksHelper(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "ok.md"), []byte("## Sec\n"), 0o644); err != nil {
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
