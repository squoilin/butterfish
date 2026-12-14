package butterfish

import "testing"

func TestParseCommandParams(t *testing.T) {
	cases := []struct {
		name   string
		params string
		want   string
	}{
		{"plain", `{"cmd":"ls -la"}`, "ls -la"},
		{"escaped double quotes", `{"cmd":"grep -n \"error\" app.log | head -50"}`, `grep -n "error" app.log | head -50`},
		{"escaped backslashes", `{"cmd":"grep -in \"error\\|fail\" app.log"}`, `grep -in "error\|fail" app.log`},
		{"escaped backslash-n stays two characters", `{"cmd":"printf 'a\\nb'"}`, `printf 'a\nb'`},
		{"whitespace around json", " {\n  \"cmd\": \"echo hi\"\n} ", "echo hi"},
		{"trailing newline trimmed", `{"cmd":"ls -la\n"}`, "ls -la"},
		// malformed: unescaped inner quotes, regex fallback keeps the raw text
		{"unescaped quotes fallback", `{"cmd":"echo "hi""}`, `echo "hi"`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseCommandParams(tc.params)
			if err != nil {
				t.Fatalf("parseCommandParams(%q) error: %v", tc.params, err)
			}
			if got != tc.want {
				t.Fatalf("parseCommandParams(%q) = %q, want %q", tc.params, got, tc.want)
			}
		})
	}
}

// Multi-line commands are legitimate (qwen4 writing a systemd unit with a
// heredoc was rejected three times by the old single-line rule); they are
// staged as a bracketed paste, see writeCommandToChild.
func TestParseCommandParamsAllowsMultiLineCommands(t *testing.T) {
	heredoc := "cat > ~/.config/systemd/user/qwen4.service << 'EOF'\n[Unit]\nDescription=Qwen4\n\n[Install]\nWantedBy=default.target\nEOF"
	params := `{"cmd":"cat > ~/.config/systemd/user/qwen4.service << 'EOF'\n[Unit]\nDescription=Qwen4\n\n[Install]\nWantedBy=default.target\nEOF\n"}`
	got, err := parseCommandParams(params)
	if err != nil || got != heredoc {
		t.Fatalf("expected the heredoc to be accepted unchanged, got %q, %v", got, err)
	}
	got, err = parseCommandParams(`{"cmd":"cd /tmp\r\nls"}`)
	if err != nil || got != "cd /tmp\nls" {
		t.Fatalf("expected CRLF to be normalized, got %q, %v", got, err)
	}
}

// Prose with tool-call markup in cmd (seen with LFM3:
// {"cmd":"\n\n\n</invoke>\n\nI'll run lsusb.</think><tool_call>..."}) and
// control characters that act as keystrokes are rejected.
func TestParseCommandParamsRejectsMarkupAndControlCharacters(t *testing.T) {
	for _, params := range []string{
		`{"cmd":"<parameter=cmd>\nls -la"}`,
		`{"cmd":"\n\n\n</invoke>\n\nI'll run lsusb.</think><tool_call>"}`,
		`{"cmd":"ls\tfoo"}`,
		`{"cmd":"echo \u0003"}`,
		`{"cmd":"ls\rrm -rf build"}`,
		`{"cmd":"  \n "}`,
	} {
		if cmd, err := parseCommandParams(params); err == nil {
			t.Fatalf("parseCommandParams(%q) = %q, expected an error", params, cmd)
		}
	}
}

func TestParseCommandParamsRejectsOtherShapes(t *testing.T) {
	if _, err := parseCommandParams(`{"command":"ls"}`); err == nil {
		t.Fatalf("expected an error for arguments without cmd")
	}
}
