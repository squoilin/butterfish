package butterfish

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/bakks/butterfish/prompt"
	"github.com/bakks/butterfish/util"
)

func historyWithShellPairs(n int) *ShellHistory {
	h := NewShellHistory()
	for i := 0; i < n; i++ {
		h.Append(historyTypeShellInput, "cmd"+string(rune('a'+i)))
		h.Append(historyTypeShellOutput, "out"+string(rune('a'+i)))
	}
	return h
}

func TestHistoryWindowLimitsSpecialModeHistory(t *testing.T) {
	config := MakeButterfishConfig()
	config.ShellAgentHistoryBlocks = 4
	h := historyWithShellPairs(4) // 8 shell blocks: cmda, outa, ... cmdd, outd
	// an earlier goal's model text and tool call, just before the new goal
	h.Append(historyTypeLLMOutput, "Now I'll show the CPU model")
	h.AddFunctionCall("command", `{"cmd":"lscpu"}`, "call_old")
	state := &ShellState{
		Butterfish: &ButterfishCtx{Config: config},
		History:    h,
	}
	state.SpecialModeHistoryStart = h.Len() // 10

	if w := state.historyWindow(); w != (historyWindow{}) {
		t.Fatalf("expected the whole history outside special mode, got %+v", w)
	}

	state.SpecialMode = true
	state.SpecialModeType = specialModeAgent
	w := state.historyWindow()
	// the last 4 shell I/O blocks start at index 4 (cmdc); the earlier goal's
	// two blocks at 8-9 don't use up the budget
	if w.minIndex != 4 || w.goalStart != 10 {
		t.Fatalf("expected window [4, goal 10), got %+v", w)
	}
	// blocks added during the goal are always included
	h.Append(historyTypePrompt, "list the usb devices")
	blocks, _ := getHistoryBlocksByTokens(h, mustTestEncoder(t), 1024, 100000, 4, w)
	var got []string
	for _, b := range blocks {
		got = append(got, b.Content+b.FunctionParams)
	}
	want := []string{"cmdc", "outc", "cmdd", "outd", "list the usb devices"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("expected %v (shell I/O before the goal, no earlier tool call or model text), got %v", want, got)
	}

	config.ShellAgentHistoryBlocks = -1
	if w := state.historyWindow(); w != (historyWindow{}) {
		t.Fatalf("expected -1 to send the whole history, got %+v", w)
	}
	config.ShellAgentHistoryBlocks = 50
	if w := state.historyWindow(); w.minIndex != 0 {
		t.Fatalf("expected the floor clamped to 0, got %+v", w)
	}
}

func TestRejectedBlocksOnlySentWhileNewest(t *testing.T) {
	h := NewShellHistory()
	h.Append(historyTypePrompt, "goal")
	h.AddFunctionCall("command", `{"cmd":"\n</invoke> junk"}`, "call_1")
	h.RejectFunctionCall("command", "call_1", `{"cmd":""}`)
	h.AppendFunctionOutput("command", "call_1", "Rejected, nothing was run")
	h.MarkLastBlockRejected()

	enc := mustTestEncoder(t)
	blocks, _ := getHistoryBlocksByTokens(h, enc, 1024, 100000, 4, historyWindow{})
	if len(blocks) != 3 {
		t.Fatalf("expected the newest rejected exchange to be sent, got %d blocks", len(blocks))
	}
	if blocks[1].FunctionParams != `{"cmd":""}` {
		t.Fatalf("expected scrubbed params, got %q", blocks[1].FunctionParams)
	}

	// an accepted call afterwards drops the old rejected exchange
	h.AddFunctionCall("command", `{"cmd":"ls"}`, "call_2")
	h.AppendFunctionOutput("command", "call_2", "Exit Code: 0")
	blocks, _ = getHistoryBlocksByTokens(h, enc, 1024, 100000, 4, historyWindow{})
	if len(blocks) != 3 {
		t.Fatalf("expected goal + accepted call + output, got %d blocks: %+v", len(blocks), blocks)
	}
	for _, b := range blocks {
		if b.ToolCallId == "call_1" {
			t.Fatalf("rejected call_1 should not be sent anymore: %+v", blocks)
		}
	}
}

func newRejectTestState(requests chan *util.CompletionRequest, out *bytes.Buffer) *ShellState {
	config := MakeButterfishConfig()
	config.ShellPromptModel = BestCompletionModel
	config.ShellMaxHistoryBlockTokens = 1024 // CLI default; 0 truncates every block
	return &ShellState{
		Butterfish: &ButterfishCtx{
			Config:    config,
			LLMClient: agentRetryLLM{requests: requests},
			PromptLibrary: agentModePromptLibrary{
				prompts: map[string]string{
					prompt.AgentModeSystemMessage: "agent prompt for {goal} on {sysinfo}",
				},
			},
		},
		PromptAgentAnswerWriter: out,
		PromptAnswerWriter:      out,
		PromptOutputChan:        make(chan *util.CompletionResponse, 8),
		History:                 NewShellHistory(),
		Color:                   DarkShellColorScheme,
		SpecialMode:             true,
		SpecialModeType:         specialModeAgent,
		SpecialModeGoal:         "list usb ports",
		PromptMaxTokens:         gpt5ShellMaxPromptTokens,
	}
}

func TestRejectCommandCallScrubsHistoryAndRetries(t *testing.T) {
	out := &bytes.Buffer{}
	requests := make(chan *util.CompletionRequest, 8)
	state := newRejectTestState(requests, out)

	junk := "{\"cmd\":\"\\n\\n\\n</invoke>\\n\\nI'll run lsusb.</think><tool_call>\"}"
	state.History.AddFunctionCall("command", junk, "call_1")
	state.ActiveFunction = "command"
	state.ActiveFunctionCallID = "call_1"

	_, err := parseCommandParams(junk)
	if err == nil {
		t.Fatal("expected junk arguments to be rejected")
	}
	state.rejectCommandCall(err, state.AgentModeFunctionResponse)

	if !state.SpecialMode {
		t.Fatal("expected agent mode to continue after one rejection")
	}
	if state.RejectedCommandCount != 1 {
		t.Fatalf("expected 1 rejection, got %d", state.RejectedCommandCount)
	}
	select {
	case req := <-requests:
		for _, b := range req.HistoryBlocks {
			if strings.Contains(b.FunctionParams, "invoke") || strings.Contains(b.Content, "invoke") {
				t.Fatalf("malformed arguments were sent back to the model: %+v", req.HistoryBlocks)
			}
		}
		last := req.HistoryBlocks[len(req.HistoryBlocks)-1]
		if !strings.Contains(last.Content, "Rejected, nothing was run") {
			t.Fatalf("expected the rejection to be the last history block, got %+v\nall: %+v", last, req.HistoryBlocks)
		}
	case <-time.After(time.Second):
		t.Fatal("expected a retry request")
	}
}

func TestRejectCommandCallStopsAfterRepeatedFailures(t *testing.T) {
	out := &bytes.Buffer{}
	requests := make(chan *util.CompletionRequest, 8)
	state := newRejectTestState(requests, out)

	for i := 1; i <= maxRejectedCommandCalls; i++ {
		id := "call_" + string(rune('0'+i))
		state.History.AddFunctionCall("command", `{"cmd":"a\nb"}`, id)
		state.ActiveFunction = "command"
		state.ActiveFunctionCallID = id
		state.rejectCommandCall(errors.New("multi-line"), state.AgentModeFunctionResponse)
	}

	if state.SpecialMode {
		t.Fatal("expected agent mode to stop after repeated rejections")
	}
	if !strings.Contains(out.String(), "unusable commands in a row") {
		t.Fatalf("expected a stop message, got %q", out.String())
	}
	// retries are sent from goroutines: wait for them, then check none follow
	for i := 0; i < maxRejectedCommandCalls-1; i++ {
		select {
		case <-requests:
		case <-time.After(time.Second):
			t.Fatalf("expected %d retries before stopping, got %d", maxRejectedCommandCalls-1, i)
		}
	}
	select {
	case <-requests:
		t.Fatal("expected no request after agent mode stopped")
	case <-time.After(200 * time.Millisecond):
	}
}

func TestParentInputDroppedWhileWaitingForModel(t *testing.T) {
	parentOut := &bytes.Buffer{}
	child := &bytes.Buffer{}
	state := &ShellState{
		Butterfish:           &ButterfishCtx{Config: MakeButterfishConfig()},
		ParentOut:            parentOut,
		ChildIn:              child,
		PromptResponseCancel: func() {},
	}
	state.setState(statePromptResponse)

	if left := state.ParentInput(context.Background(), []byte("@show disk usage")); len(left) != 0 {
		t.Fatalf("expected input to be consumed (dropped), got %q left over", left)
	}
	state.ParentInput(context.Background(), []byte("more"))
	if parentOut.String() != "\a" {
		t.Fatalf("expected exactly one bell, got %q", parentOut.String())
	}
	if child.Len() != 0 {
		t.Fatalf("expected nothing forwarded to the shell, got %q", child.String())
	}

	// a new wait rings again
	state.setState(stateNormal)
	state.setState(statePromptResponse)
	state.ParentInput(context.Background(), []byte("x"))
	if parentOut.String() != "\a\a" {
		t.Fatalf("expected a bell for the new wait, got %q", parentOut.String())
	}
}

func TestAutosuggestSkipsRepeatOfLastCommand(t *testing.T) {
	history := NewShellHistory()
	history.Append(historyTypeShellInput, "dmidecode -t memory\n")
	history.Append(historyTypeShellOutput, "# dmidecode 3.5\n")

	run := func(suggestion string) *AutosuggestResult {
		ch := make(chan *AutosuggestResult, 1)
		llm := &recordingLLM{completionResponse: &util.CompletionResponse{Completion: suggestion}}
		RequestCancelableAutosuggest(context.Background(), 0, "", "{history}", llm,
			DefaultAutosuggestModel, "", false, history, 1024, ch, mustTestEncoder(t))
		select {
		case r := <-ch:
			return r
		default:
			return nil
		}
	}

	if r := run("dmidecode -t memory"); r != nil {
		t.Fatalf("expected the repeated command to be dropped, got %+v", r)
	}
	if r := run("free -h"); r == nil || r.Suggestion != "free -h" {
		t.Fatalf("expected a different suggestion to pass, got %+v", r)
	}
}

func TestServerUnreachableErrorsAreNotRetried(t *testing.T) {
	err := `POST "http://127.0.0.1:8092/v1/responses": dial tcp 127.0.0.1:8092: connect: connection refused`
	if !isServerUnreachableError(err) || !isNonRetryablePromptError(err) {
		t.Fatal("expected connection refused to be unreachable and not retried")
	}
	if isServerUnreachableError("http2: response body closed") {
		t.Fatal("did not expect a stream error to count as unreachable")
	}
}

func TestInitAutosuggestLLM(t *testing.T) {
	main := &recordingLLM{}
	config := MakeButterfishConfig()
	config.OpenAIToken = "sk-local"
	config.BaseURL = "http://127.0.0.1:8092/v1/responses"

	if got := initAutosuggestLLM(config, main); got != main {
		t.Fatal("expected the main client when no autosuggest URL is set")
	}
	config.AutosuggestBaseURL = "http://127.0.0.1:8092/v1/"
	if got := initAutosuggestLLM(config, main); got != main {
		t.Fatal("expected the main client when the autosuggest URL is the same endpoint")
	}
	config.AutosuggestBaseURL = "http://127.0.0.1:8088/v1"
	if got := initAutosuggestLLM(config, main); got == main {
		t.Fatal("expected a separate client for another endpoint")
	}
}

func TestNewRequestOverStagedCommandLeavesAgentMode(t *testing.T) {
	child := &bytes.Buffer{}
	out := &bytes.Buffer{}
	state := &ShellState{
		Butterfish:              &ButterfishCtx{Config: MakeButterfishConfig()},
		ParentOut:               out,
		ChildIn:                 child,
		PromptAgentAnswerWriter: out,
		Color:                   DarkShellColorScheme,
		SpecialMode:             true,
		SpecialModeType:         specialModeAgent,
		ActiveFunction:          "command",
		History:                 NewShellHistory(),
	}
	state.setState(stateNormal)
	state.stagedCommandUntouched = true

	left := state.ParentInput(context.Background(), []byte("@list usb"))
	if string(left) != "\x03@list usb" {
		t.Fatalf("expected a Ctrl-C to be injected before the new request, got %q", left)
	}
	if child.Len() != 0 {
		t.Fatalf("nothing should reach the shell yet, got %q", child.String())
	}
	// the injected Ctrl-C leaves agent mode and discards the staged command
	left = state.ParentInput(context.Background(), left)
	if state.SpecialMode {
		t.Fatal("expected agent mode to be left")
	}
	if child.String() != "\x03" || string(left) != "@list usb" {
		t.Fatalf("expected Ctrl-C to the shell and the request left over, got child=%q left=%q", child.String(), left)
	}
}

func TestEditingStagedCommandStillReachesShell(t *testing.T) {
	child := &bytes.Buffer{}
	state := &ShellState{
		Butterfish:      &ButterfishCtx{Config: MakeButterfishConfig()},
		ParentOut:       &bytes.Buffer{},
		ChildIn:         child,
		SpecialMode:     true,
		SpecialModeType: specialModeAgent,
		ActiveFunction:  "command",
	}
	state.setState(stateNormal)
	state.stagedCommandUntouched = true

	// a normal edit is forwarded, and afterwards "!" is just a character
	state.ParentInput(context.Background(), []byte(" -a"))
	state.ParentInput(context.Background(), []byte("!"))
	if child.String() != " -a!" || !state.SpecialMode {
		t.Fatalf("expected edits forwarded and mode kept, got child=%q special=%v", child.String(), state.SpecialMode)
	}
}

func TestWriteCommandToChildUsesBracketedPasteForMultiLine(t *testing.T) {
	heredoc := "cat > f << 'EOF'\na\nEOF"
	cases := []struct {
		name    string
		paste   bool
		command string
		submit  bool
		want    string
	}{
		{"single line staged", true, "ls -la", false, "ls -la"},
		{"multi-line staged as paste, no Enter", true, heredoc, false, "\x1b[200~" + heredoc + "\x1b[201~"},
		{"multi-line auto-run as paste + Enter", true, heredoc, true, "\x1b[200~" + heredoc + "\x1b[201~\n"},
		{"no paste support, auto-run typed raw", false, heredoc, true, heredoc + "\n"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			child := &bytes.Buffer{}
			state := &ShellState{ChildIn: child, childBracketedPaste: tc.paste}
			state.writeCommandToChild(tc.command, tc.submit)
			if child.String() != tc.want {
				t.Fatalf("got %q, want %q", child.String(), tc.want)
			}
		})
	}
}

func TestMultiLineCommandNeedsPasteOnlyWhenConfirming(t *testing.T) {
	state := &ShellState{}
	if err := state.multiLineCommandError("ls -la"); err != nil {
		t.Fatalf("single line should pass: %v", err)
	}
	if err := state.multiLineCommandError("a\nb"); err == nil || !strings.Contains(err.Error(), "printf") {
		t.Fatalf("expected a multi-line command to be refused without paste support, with a printf hint, got %v", err)
	}
	state.childBracketedPaste = true
	if err := state.multiLineCommandError("a\nb"); err != nil {
		t.Fatalf("expected paste support to allow it: %v", err)
	}
	state.childBracketedPaste = false
	state.SpecialModeUnsafe = true
	if err := state.multiLineCommandError("a\nb"); err != nil {
		t.Fatalf("expected auto-run mode to allow it: %v", err)
	}
}

func TestParsePS1DiscountsReadlineRedraw(t *testing.T) {
	prompt := PROMPT_PREFIX + "~$ " + EMOJI_DEFAULT + " 0" + PROMPT_SUFFIX + " "
	newState := func() *ShellState {
		return &ShellState{Butterfish: &ButterfishCtx{Config: &ButterfishConfig{}}}
	}

	// bash 5.3 prints the prompt, then "\r" and the prompt again
	state := newState()
	_, n, cleaned := state.ParsePS1("out\r\n" + prompt + "\r" + prompt)
	if n != 1 {
		t.Fatalf("expected a redrawn prompt to count once, got %d", n)
	}
	if want := "out\r\n~$ " + EMOJI_DEFAULT + " "; cleaned != want {
		t.Fatalf("expected the prompt once in %q, got %q", want, cleaned)
	}

	// the same split across reads, at every position
	data := "out\r\n" + prompt + "\r" + prompt
	for cut := 1; cut < len(data); cut++ {
		state = newState()
		_, a, _ := state.ParsePS1(data[:cut])
		_, b, _ := state.ParsePS1(data[cut:])
		if a+b != 1 {
			t.Fatalf("cut at %d: expected 1 prompt in total, got %d+%d", cut, a, b)
		}
	}

	// two real prompts (Enter on an empty line) still count twice, also split
	two := prompt + "\r\n" + prompt
	for cut := 1; cut < len(two); cut++ {
		state = newState()
		_, a, _ := state.ParsePS1(two[:cut])
		_, b, _ := state.ParsePS1(two[cut:])
		if a+b != 2 {
			t.Fatalf("cut at %d: expected 2 prompts, got %d+%d", cut, a, b)
		}
	}
	// the exit status comes from the last prompt
	state = newState()
	if status, _, _ := state.ParsePS1(PROMPT_PREFIX + EMOJI_DEFAULT + " 127" + PROMPT_SUFFIX + " "); status != 127 {
		t.Fatalf("expected status 127, got %d", status)
	}
	// zsh's " \r" before a prompt is not a redraw
	state = newState()
	if _, n, _ := state.ParsePS1("%" + "   \r \r" + prompt); n != 1 {
		t.Fatalf("expected 1 prompt after zsh's line clearing, got %d", n)
	}
}

func newUserInputTestState(out, child *bytes.Buffer) *ShellState {
	return &ShellState{
		Butterfish:              &ButterfishCtx{Config: MakeButterfishConfig()},
		ParentOut:               out,
		ChildIn:                 child,
		PromptAgentAnswerWriter: out,
		PromptAnswerWriter:      out,
		Color:                   DarkShellColorScheme,
		History:                 NewShellHistory(),
		SpecialMode:             true,
		SpecialModeType:         specialModeAgent,
		SpecialModeUnsafe:       true,
		ActiveFunction:          "user_input",
		ActiveFunctionCallID:    "call_q",
		HasRunningChildrenFn:    func() bool { return true },
	}
}

func TestUserInputAnswersCallAndWaitsForReply(t *testing.T) {
	out, child := &bytes.Buffer{}, &bytes.Buffer{}
	state := newUserInputTestState(out, child)
	state.History.AddFunctionCall("user_input", `{"question":"Check versions?"}`, "call_q")

	state.AgentModeFunction(&util.CompletionResponse{
		Completion:         "Here is how.\n\nWould you like more details?",
		FunctionName:       "user_input",
		FunctionParameters: `{"question":"Would you like me to check versions?"}`,
	})

	if !state.isAgentMode() || !state.awaitingUserReply || state.ActiveFunction != "" {
		t.Fatalf("expected agent mode waiting for a reply with no active function, got mode=%v waiting=%v active=%q",
			state.isAgentMode(), state.awaitingUserReply, state.ActiveFunction)
	}
	var answered bool
	state.History.IterateBlocks(func(b *HistoryBuffer) bool {
		if b.Type == historyTypeFunctionOutput && b.ToolCallID == "call_q" && b.Content.String() == userInputCallOutput {
			answered = true
		}
		return true
	})
	if !answered {
		t.Fatal("expected the user_input call to be answered in the history")
	}
	text := out.String()
	if strings.Contains(text, "check versions") {
		t.Fatalf("the question was already asked in the text and should not be printed again: %q", text)
	}
	if !strings.HasPrefix(text, "\n") {
		t.Fatalf("expected a line break after the streamed text, got %q", text)
	}

	// a reply starting with a capital letter keeps the goal open
	state.leaveAgentModeForInput([]byte("Yes"))
	if !state.isAgentMode() {
		t.Fatal("a reply should keep agent mode")
	}

	// a shell command leaves agent mode and reaches the shell
	state.ParentInput(context.Background(), []byte("sudo bash"))
	if state.SpecialMode || state.awaitingUserReply {
		t.Fatal("expected a shell command to leave agent mode")
	}
	if child.String() != "sudo bash" {
		t.Fatalf("expected the command to reach the shell, got %q", child.String())
	}
}

func TestUserInputPrintsQuestionNotInText(t *testing.T) {
	out, child := &bytes.Buffer{}, &bytes.Buffer{}
	state := newUserInputTestState(out, child)
	state.AgentModeFunction(&util.CompletionResponse{
		Completion:         "I found two kernels.\n",
		FunctionName:       "user_input",
		FunctionParameters: `{"question":"Which one should I keep?"}`,
	})
	if !strings.Contains(out.String(), "Which one should I keep?") {
		t.Fatalf("expected the question to be printed, got %q", out.String())
	}

	// "!" for a new goal leaves the waiting goal before the prompt starts
	state.leaveAgentModeForInput([]byte("!!check gpu"))
	if state.SpecialMode {
		t.Fatal("expected a new request to leave the waiting goal")
	}
}
