package main

import (
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

// TestFlagsDocumented fails when a flag registered by a subcommand is not
// mentioned (as "-name") in README.md or docs/RESULTS.md.
func TestFlagsDocumented(t *testing.T) {
	var docs strings.Builder
	var readme string
	for _, p := range []string{"../../README.md", "../../docs/RESULTS.md"} {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		docs.Write(b)
		if strings.HasSuffix(p, "README.md") {
			readme = string(b)
		}
	}
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	re := regexp.MustCompile(`\bfs\.(?:String|Int|Int64|Bool|Float64|Duration|Uint)\(\s*"([^"]+)"`)
	seen := map[string]bool{}
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		for _, m := range re.FindAllStringSubmatch(string(b), -1) {
			seen[m[1]] = true
		}
	}
	if len(seen) < 10 {
		t.Fatalf("flag scan found only %d flags; regexp is stale", len(seen))
	}
	for name := range seen {
		pat := regexp.MustCompile("(^|[^A-Za-z0-9-])-{1,2}" + regexp.QuoteMeta(name) + `([^A-Za-z0-9-]|$)`)
		if !pat.MatchString(docs.String()) {
			t.Errorf("flag -%s is not documented in README.md or docs/RESULTS.md", name)
		}
	}
	for _, name := range staleFlags(readme, seen) {
		t.Errorf("README.md documents flag -%s but no subcommand registers it", name)
	}
}

// staleFlags returns the backticked "-flag" mentions in doc that are not in
// registered. Only backticked tokens that start with a lowercase letter are
// considered, so prose hyphens and negative numbers are ignored.
func staleFlags(doc string, registered map[string]bool) []string {
	re := regexp.MustCompile("`-{1,2}([a-z][a-z0-9-]*)")
	seen := map[string]bool{}
	var out []string
	for _, m := range re.FindAllStringSubmatch(doc, -1) {
		if !registered[m[1]] && !seen[m[1]] {
			seen[m[1]] = true
			out = append(out, m[1])
		}
	}
	sort.Strings(out)
	return out
}

func TestStaleFlags(t *testing.T) {
	reg := map[string]bool{"grace": true, "restart": true}
	got := staleFlags("use `-grace 30` and `-old-flag`, not `-restart`; `-old-flag` again", reg)
	if len(got) != 1 || got[0] != "old-flag" {
		t.Fatalf("got %v, want [old-flag]", got)
	}
	if got := staleFlags("`-grace=1` -unticked", reg); len(got) != 0 {
		t.Fatalf("got %v, want none", got)
	}
}

// simplificationFlags returns, per bullet of the "Known simplifications"
// section of doc, the backticked -flag names that bullet mentions.
func simplificationFlags(doc string) map[string][]string {
	i := strings.Index(doc, "## Known simplifications")
	if i < 0 {
		return nil
	}
	sec := doc[i+3:]
	if j := strings.Index(sec, "\n## "); j >= 0 {
		sec = sec[:j]
	}
	re := regexp.MustCompile("`-{1,2}([a-z][a-z0-9-]*)")
	out := map[string][]string{}
	for _, b := range strings.Split(sec, "\n- **")[1:] {
		title := b
		if k := strings.Index(b, "**"); k >= 0 {
			title = b[:k]
		}
		out[title] = nil
		for _, m := range re.FindAllStringSubmatch(b, -1) {
			out[title] = append(out[title], m[1])
		}
	}
	return out
}

func TestSimplificationFlagsParse(t *testing.T) {
	doc := "## Known simplifications in x\n\n- **A.** use `-grace 30` and `-restart-sweep`.\n- **B.** no flags\n\n## Next\n- **C.** `-other`\n"
	got := simplificationFlags(doc)
	if len(got["A."]) != 2 || got["A."][1] != "restart-sweep" || len(got["B."]) != 0 || len(got["C."]) != 0 {
		t.Fatalf("got %v", got)
	}
}

// TestKnownSimplificationsFlags fails when a "Known simplifications" bullet
// names a flag that no subcommand registers, and requires the grace and
// restart bullets to point at the flags that now model them.
func TestKnownSimplificationsFlags(t *testing.T) {
	b, err := os.ReadFile("../../docs/RESULTS.md")
	if err != nil {
		t.Fatal(err)
	}
	files, _ := filepath.Glob("*.go")
	re := regexp.MustCompile(`\bfs\.\w+\(\s*"([^"]+)"`)
	reg := map[string]bool{}
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		src, _ := os.ReadFile(f)
		for _, m := range re.FindAllStringSubmatch(string(src), -1) {
			reg[m[1]] = true
		}
	}
	got := simplificationFlags(string(b))
	if len(got) == 0 {
		t.Fatal("Known simplifications section not found")
	}
	for title, flags := range got {
		for _, f := range flags {
			if !reg[f] {
				t.Errorf("bullet %q names -%s, which no subcommand registers", title, f)
			}
		}
	}
	want := map[string]string{"No eviction grace period.": "grace", "Fixed 60 s restart.": "restart"}
	for title, flag := range want {
		found := false
		for _, f := range got[title] {
			found = found || f == flag
		}
		if !found {
			t.Errorf("bullet %q should mention `-%s`", title, flag)
		}
	}
}
