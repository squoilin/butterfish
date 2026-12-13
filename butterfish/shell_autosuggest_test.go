package butterfish

import "testing"

func TestStripThinkBlocks(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{"no tags unchanged", "git status", "git status"},
		{"no tags keeps whitespace", " ls -l\n", " ls -l\n"},
		{"closed block removed", "<think>user ran ls before</think>\nls -la", "ls -la"},
		{"unclosed block dropped", "<think>We need to predict a new Unix shell command", ""},
		{"text before unclosed block kept", "git st<think>maybe status", "git st"},
		{"orphan close tag", "reasoning from template prefix</think>git log", "git log"},
		{"two blocks", "<think>a</think>git <think>b</think>push", "git push"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := stripThinkBlocks(tc.in); got != tc.want {
				t.Fatalf("stripThinkBlocks(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}
