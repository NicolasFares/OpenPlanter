// Claude Code model: runs each turn through the locally installed `claude` CLI
// (`claude -p`), so requests use whatever account Claude Code is signed in with,
// e.g. a Claude Pro/Max subscription. Personal use only: Anthropic's terms do not
// allow a distributed third-party app to offer claude.ai sign-in.
//
// Claude Code's own tools are switched off (`--tools ""`); OpenPlanter's tools are
// described in the system prompt and called with `<tool_call>{json}</tool_call>`
// blocks, which this adapter turns back into `ToolCall`s for the normal engine loop.

use std::path::PathBuf;
use std::process::Stdio;

use anyhow::{anyhow, Context};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio_util::sync::CancellationToken;

use super::{BaseModel, Message, ModelTurn, ToolCall};
use crate::events::{DeltaEvent, DeltaKind};

/// Model ids for this provider look like `claude-code:claude-opus-5-5`.
pub const MODEL_PREFIX: &str = "claude-code:";

pub struct ClaudeCodeModel {
    model: String,
    reasoning_effort: Option<String>,
}

impl ClaudeCodeModel {
    pub fn new(model: String, reasoning_effort: Option<String>) -> Self {
        Self { model, reasoning_effort }
    }

    /// The model name passed to `claude --model` (prefix removed).
    fn cli_model(&self) -> &str {
        self.model.strip_prefix(MODEL_PREFIX).unwrap_or(&self.model)
    }

    fn system_prompt(messages: &[Message], tools: &[serde_json::Value]) -> String {
        let base = messages
            .iter()
            .find_map(|m| match m {
                Message::System { content } => Some(content.as_str()),
                _ => None,
            })
            .unwrap_or("");
        let tool_json = serde_json::to_string_pretty(tools).unwrap_or_default();
        format!(
            "{base}\n\n## Calling tools\n\n\
             You call tools by writing one block per call, anywhere in your reply:\n\n\
             <tool_call>\n{{\"name\": \"<tool name>\", \"arguments\": {{...}}}}\n</tool_call>\n\n\
             The arguments must be one JSON object that matches the tool's input schema. \
             You may write several blocks in one reply. After your last block, stop: the results \
             arrive in the next message as <tool_result> blocks. Never write <tool_result> yourself. \
             A reply with no <tool_call> block is your final answer.\n\n\
             The conversation so far is sent as tagged blocks (<user>, <assistant>, <tool_result>, \
             <system_note>); continue it as the assistant.\n\n\
             Available tools:\n{tool_json}\n"
        )
    }

    /// One text block per message, so Claude Code's prompt cache hits on the
    /// unchanged prefix of the conversation between steps.
    fn transcript_blocks(messages: &[Message]) -> Vec<serde_json::Value> {
        let mut first_system = true;
        let mut names = std::collections::HashMap::new();
        let mut blocks = Vec::new();
        for msg in messages {
            let text = match msg {
                Message::System { content } => {
                    if first_system {
                        first_system = false;
                        continue;
                    }
                    format!("<system_note>\n{content}\n</system_note>")
                }
                Message::User { content } => format!("<user>\n{content}\n</user>"),
                Message::Assistant { content, tool_calls } => {
                    let mut s = String::from("<assistant>\n");
                    s.push_str(content);
                    for tc in tool_calls.iter().flatten() {
                        names.insert(tc.id.clone(), tc.name.clone());
                        let args: serde_json::Value =
                            serde_json::from_str(&tc.arguments).unwrap_or(serde_json::json!({}));
                        let call = serde_json::json!({"name": tc.name, "arguments": args});
                        s.push_str(&format!("\n<tool_call>\n{call}\n</tool_call>"));
                    }
                    s.push_str("\n</assistant>");
                    s
                }
                Message::Tool { tool_call_id, content } => {
                    let name = names.get(tool_call_id).map(String::as_str).unwrap_or("");
                    format!("<tool_result name=\"{name}\">\n{content}\n</tool_result>")
                }
            };
            blocks.push(serde_json::json!({"type": "text", "text": text}));
        }
        blocks
    }

    /// Split `<tool_call>` blocks out of the reply. Returns (prose, calls).
    fn parse_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
        let mut prose = String::new();
        let mut calls = Vec::new();
        let mut rest = text;
        while let Some(start) = rest.find("<tool_call>") {
            prose.push_str(&rest[..start]);
            let after = &rest[start + "<tool_call>".len()..];
            let Some(end) = after.find("</tool_call>") else {
                rest = "";
                break; // unterminated block: drop it
            };
            let body = after[..end].trim();
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
                if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                    let args = v.get("arguments").cloned().unwrap_or(serde_json::json!({}));
                    calls.push(ToolCall {
                        id: format!("cc_{}", calls.len() + 1),
                        name: name.to_string(),
                        arguments: args.to_string(),
                    });
                }
            }
            rest = &after[end + "</tool_call>".len()..];
        }
        if calls.is_empty() {
            prose.push_str(rest); // anything after the last call is model-invented, so keep it only for final answers
        }
        // Make ids unique across turns: the engine keys tool results by id.
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for c in &mut calls {
            c.id = format!("{}_{stamp}", c.id);
        }
        (prose.trim().to_string(), calls)
    }
}

/// Locate the `claude` binary. GUI apps on macOS don't inherit the shell PATH,
/// so also check the usual install locations.
pub fn find_claude_binary() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("OPENPLANTER_CLAUDE_BIN") {
        if !p.trim().is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        dirs.push(home.join(".local/bin"));
        dirs.push(home.join(".claude/local"));
    }
    dirs.push("/opt/homebrew/bin".into());
    dirs.push("/usr/local/bin".into());
    dirs.into_iter().map(|d| d.join("claude")).find(|p| p.is_file())
}

#[async_trait::async_trait]
impl BaseModel for ClaudeCodeModel {
    async fn chat(&self, messages: &[Message], tools: &[serde_json::Value]) -> anyhow::Result<ModelTurn> {
        let noop = |_: DeltaEvent| {};
        self.chat_stream(messages, tools, &noop, &CancellationToken::new()).await
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: &[serde_json::Value],
        on_delta: &(dyn Fn(DeltaEvent) + Send + Sync),
        cancel: &CancellationToken,
    ) -> anyhow::Result<ModelTurn> {
        let bin = find_claude_binary().ok_or_else(|| {
            anyhow!("Claude Code CLI not found. Install it and run `claude` once to sign in, or set OPENPLANTER_CLAUDE_BIN.")
        })?;

        let mut cmd = tokio::process::Command::new(bin);
        cmd.args([
            "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--model", self.cli_model(),
            "--tools", "",
            "--setting-sources", "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--system-prompt", &Self::system_prompt(messages, tools),
        ]);
        if let Some(e) = self.reasoning_effort.as_deref().map(str::trim) {
            if matches!(e, "low" | "medium" | "high" | "xhigh" | "max") {
                cmd.args(["--effort", e]);
            }
        }
        // No project files: keep Claude Code from picking up a CLAUDE.md in the workspace.
        // An API key in the env would make `claude` bill it instead of its own sign-in.
        cmd.env_remove("ANTHROPIC_API_KEY").env_remove("ANTHROPIC_AUTH_TOKEN");
        cmd.current_dir(std::env::temp_dir())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn().context("failed to start Claude Code CLI")?;
        let input = serde_json::json!({
            "type": "user",
            "message": {"role": "user", "content": Self::transcript_blocks(messages)},
        });
        {
            let mut stdin = child.stdin.take().context("no stdin")?;
            stdin.write_all(format!("{input}\n").as_bytes()).await?;
        } // drop closes stdin so the CLI starts

        let mut lines = BufReader::new(child.stdout.take().context("no stdout")?).lines();
        let mut text = String::new();
        let mut thinking = String::new();
        let mut result: Option<serde_json::Value> = None;

        loop {
            let line = tokio::select! {
                _ = cancel.cancelled() => {
                    let _ = child.kill().await;
                    return Err(anyhow!("Cancelled"));
                }
                l = lines.next_line() => l?,
            };
            let Some(line) = line else { break };
            let Ok(ev) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
            match ev.get("type").and_then(|t| t.as_str()) {
                Some("stream_event") => {
                    let delta = &ev["event"]["delta"];
                    match delta["type"].as_str() {
                        Some("text_delta") => {
                            let t = delta["text"].as_str().unwrap_or("");
                            text.push_str(t);
                            on_delta(DeltaEvent { kind: DeltaKind::Text, text: t.to_string() });
                        }
                        Some("thinking_delta") => {
                            let t = delta["thinking"].as_str().unwrap_or("");
                            thinking.push_str(t);
                            on_delta(DeltaEvent { kind: DeltaKind::Thinking, text: t.to_string() });
                        }
                        _ => {}
                    }
                }
                Some("result") => result = Some(ev),
                _ => {}
            }
        }

        let status = child.wait().await?;
        let Some(result) = result else {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                use tokio::io::AsyncReadExt;
                let _ = stderr.read_to_string(&mut err).await;
            }
            return Err(anyhow!("Claude Code exited ({status}) without a result: {}", err.trim()));
        };
        if result["is_error"].as_bool() == Some(true) {
            let msg = result["result"].as_str().unwrap_or("unknown error");
            return Err(anyhow!("Claude Code error: {msg}"));
        }

        let usage = &result["usage"];
        let input_tokens = ["input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"]
            .iter()
            .filter_map(|k| usage[*k].as_u64())
            .sum();
        let (prose, tool_calls) = Self::parse_tool_calls(&text);
        Ok(ModelTurn {
            text: prose,
            thinking: if thinking.is_empty() { None } else { Some(thinking) },
            tool_calls,
            input_tokens,
            output_tokens: usage["output_tokens"].as_u64().unwrap_or(0),
            truncated: result["stop_reason"].as_str() == Some("max_tokens"),
            stop_reason: result["stop_reason"].as_str().map(String::from),
        })
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn provider_name(&self) -> &str {
        "claude-code"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_tool_calls() {
        let text = "Checking.\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.md\"}}\n</tool_call>\n<tool_call>{\"name\":\"list_files\",\"arguments\":{}}</tool_call>\n<tool_result>invented</tool_result>";
        let (prose, calls) = ClaudeCodeModel::parse_tool_calls(text);
        assert_eq!(prose, "Checking.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, r#"{"path":"a.md"}"#);
        assert_eq!(calls[1].name, "list_files");
        assert_ne!(calls[0].id, calls[1].id);
    }

    #[test]
    fn test_parse_final_answer_keeps_text() {
        let (prose, calls) = ClaudeCodeModel::parse_tool_calls("All done.");
        assert_eq!(prose, "All done.");
        assert!(calls.is_empty());
    }

    #[test]
    fn test_parse_skips_bad_json_and_unterminated() {
        let (_, calls) = ClaudeCodeModel::parse_tool_calls("<tool_call>not json</tool_call><tool_call>{\"name\":\"x\"");
        assert!(calls.is_empty());
    }

    #[test]
    fn test_transcript_roundtrips_tool_calls() {
        let msgs = vec![
            Message::System { content: "sys".into() },
            Message::User { content: "find x".into() },
            Message::Assistant {
                content: "Looking.".into(),
                tool_calls: Some(vec![ToolCall { id: "t1".into(), name: "read_file".into(), arguments: r#"{"path":"x"}"#.into() }]),
            },
            Message::Tool { tool_call_id: "t1".into(), content: "data".into() },
            Message::System { content: "curator note".into() },
        ];
        let blocks = ClaudeCodeModel::transcript_blocks(&msgs);
        let texts: Vec<&str> = blocks.iter().map(|b| b["text"].as_str().unwrap()).collect();
        assert_eq!(texts.len(), 4, "first system message goes to --system-prompt");
        assert_eq!(texts[0], "<user>\nfind x\n</user>");
        assert!(texts[1].contains(r#"{"arguments":{"path":"x"},"name":"read_file"}"#));
        assert_eq!(texts[2], "<tool_result name=\"read_file\">\ndata\n</tool_result>");
        assert!(texts[3].starts_with("<system_note>"));
        // What the model writes back must parse into the same call.
        let (_, calls) = ClaudeCodeModel::parse_tool_calls(texts[1]);
        assert_eq!(calls[0].name, "read_file");
    }

    /// Live: spends Claude Code usage. `cargo test -p op-core live_claude_code -- --ignored`
    #[tokio::test]
    #[ignore]
    async fn live_claude_code_tool_round_trip() {
        let model = ClaudeCodeModel::new("claude-code:claude-haiku-5-5".into(), None);
        let tools = crate::tools::defs::build_tool_defs("claude-code");
        let mut msgs = vec![
            Message::System { content: "You are a file assistant.".into() },
            Message::User { content: "Read the file notes.txt and tell me the secret word in it.".into() },
        ];
        let turn = model.chat(&msgs, &tools).await.unwrap();
        assert_eq!(turn.tool_calls.len(), 1, "text: {}", turn.text);
        assert_eq!(turn.tool_calls[0].name, "read_file");
        let tc = turn.tool_calls[0].clone();
        msgs.push(Message::Assistant { content: turn.text, tool_calls: Some(vec![tc.clone()]) });
        msgs.push(Message::Tool { tool_call_id: tc.id, content: "1: the secret word is PELICAN".into() });
        let turn = model.chat(&msgs, &tools).await.unwrap();
        assert!(turn.tool_calls.is_empty());
        assert!(turn.text.contains("PELICAN"), "{}", turn.text);
        assert!(turn.input_tokens > 0);
    }

    #[test]
    fn test_cli_model_strips_prefix() {
        assert_eq!(ClaudeCodeModel::new("claude-code:claude-opus-5-5".into(), None).cli_model(), "claude-opus-5-5");
        assert_eq!(ClaudeCodeModel::new("sonnet".into(), None).cli_model(), "sonnet");
    }
}
