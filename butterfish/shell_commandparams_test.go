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

// A decoded newline typed into the shell would run the first line without
// confirmation (seen with LFM3: {"cmd":"<parameter=cmd>\nls -la"}).
func TestParseCommandParamsRejectsEmbeddedControlCharacters(t *testing.T) {
	for _, params := range []string{
		`{"cmd":"<parameter=cmd>\nls -la"}`,
		`{"cmd":"ls\r\nrm -rf build"}`,
		`{"cmd":"ls\tfoo"}`,
		`{"cmd":"echo \u0003"}`,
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
