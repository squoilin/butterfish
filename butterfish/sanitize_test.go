package butterfish

import "testing"

func TestSanitizeTTYStringStripsOSCTitle(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{
			"debian xterm title prompt, BEL terminated",
			"\x1b]0;sylvain@pop-os: ~\x07(base) \x1b[01;32msylvain@pop-os\x1b[00m:\x1b[01;34m~\x1b[00m$ ",
			"(base) sylvain@pop-os:~$ ",
		},
		{
			"OSC terminated by ST",
			"\x1b]2;title with / and spaces\x1b\\ls -la",
			"ls -la",
		},
		{
			"alnum OSC still stripped",
			"\x1b]0;abc\x07ok",
			"ok",
		},
		{
			"plain CSI colors still stripped",
			"\x1b[01;31merror\x1b[0m: disk full",
			"error: disk full",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := sanitizeTTYString(tc.in); got != tc.want {
				t.Fatalf("sanitizeTTYString(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}
