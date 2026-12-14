# Butterfish with local models

`butterfish-local` runs `butterfish` against local OpenAI-compatible servers
(llama.cpp `llama-server`, Ollama, ...). It reads a list of endpoints, checks
which ones are up (`GET <base_url>/models`), and picks one for each role:

- **main**: prompts, Agent Mode (`!`) and Action Mode (`@`). The first
  reachable endpoint wins; if a preferred one is down you get a warning naming
  the fallback and how to start the missing server. If none is up, butterfish
  still starts and prompts fail until a server is started.
- **autosuggest**: inline suggestions, ideally a small fast model on its own
  server (`--autosuggest-base-url`). If none is up, autosuggest is disabled
  with a warning.

## Setup

```bash
install -m 755 contrib/local-llm/butterfish-local ~/.local/bin/butterfish   # or a symlink
go build -o ~/.local/libexec/butterfish ./cmd/butterfish                    # the real binary
cp contrib/local-llm/endpoints.conf.example ~/.config/butterfish/endpoints.conf
# edit the endpoints, then:
butterfish shell
```

`~/.config/butterfish/butterfish.env` still needs a token line; local servers
accept any value (`OPENAI_TOKEN=sk-local`).

Flags on the command line win over the endpoints file: `-u`/`-m` skip the main
selection, `-a`, `-A` or `--autosuggest-base-url` skip the autosuggest
selection, and `-r` / `--llm-timeout` override the endpoint options.

## Shell flags that help small local models

| Flag | Default | Why |
|------|---------|-----|
| `-r none` | `high` | Reasoning makes every agent step slow, and small models then leak their thinking into tool-call arguments |
| `--autosuggest-base-url` | `--base-url` | Keep autosuggest on a small fast model while prompts use a larger one |
| `--llm-timeout` | `60000` | Per Agent/Action Mode request, in ms |
| `--agent-history-blocks` | `6` | Blocks from just before a `!`/`@` goal sent with it, shell commands and output only; earlier goals, model replies and tool calls are left out (`-1` sends everything) |

## Multi-line commands

Agent and Action Mode accept multi-line commands, e.g. a heredoc that writes a
file. When the command waits for confirmation (`!`, `@`), it is typed into the
shell as a bracketed paste, so its newlines don't act as Enter and nothing runs
until you press Enter. This needs a shell with bracketed paste (bash >= 5.1,
zsh, fish); otherwise multi-line commands are refused in those modes and the
model is told to use a single line (`printf ... > file`). Commands containing
tool-call markup (`<tool_call>`, `</invoke>`, `</think>`, ...) are always
refused: that is the model's prose, not a command.
