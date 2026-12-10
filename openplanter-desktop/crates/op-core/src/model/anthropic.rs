// Anthropic model implementation.
//
// Uses the Anthropic Messages API with SSE streaming.

use anyhow::{anyhow, Context};
use reqwest_eventsource::{Event, RequestBuilderExt};
use tokio_util::sync::CancellationToken;

use crate::events::{DeltaEvent, DeltaKind};
use super::{BaseModel, Message, ModelTurn, ToolCall};

pub struct AnthropicModel {
    client: reqwest::Client,
    model: String,
    base_url: String,
    api_key: String,
    reasoning_effort: Option<String>,
    max_tokens: u64,
}

impl AnthropicModel {
    pub fn new(
        model: String,
        base_url: String,
        api_key: String,
        reasoning_effort: Option<String>,
    ) -> Self {
        Self {
            client: reqwest::Client::new(),
            model,
            base_url,
            api_key,
            reasoning_effort,
            max_tokens: 16384,
        }
    }

    /// Output cap per request. 4.6+/5.x models allow far more than 16K when streaming,
    /// and a big write_file (plus thinking) easily exceeds 16K.
    fn effective_max_tokens(&self) -> u64 {
        if self.is_adaptive_model() { 64_000 } else { self.max_tokens }
    }

    /// Claude 4.6 and later (incl. 5.x, Fable, Mythos): adaptive thinking + `effort`,
    /// no `budget_tokens`, no sampling parameters (both return a 400 on most of them).
    fn is_adaptive_model(&self) -> bool {
        let lower = self.model.to_lowercase().replace('.', "-");
        if lower.contains("fable") || lower.contains("mythos") {
            return true;
        }
        // claude-<family>-<major>[-<minor>]
        let rest = ["opus-", "sonnet-", "haiku-"]
            .iter()
            .find_map(|f| lower.find(f).map(|i| &lower[i + f.len()..]));
        let Some(rest) = rest else { return false };
        let mut parts = rest.split('-').map(|p| p.parse::<u32>().ok());
        match (parts.next().flatten(), parts.next().flatten()) {
            (Some(major), _) if major >= 5 => true,
            (Some(4), Some(minor)) => (6..100).contains(&minor),
            _ => false,
        }
    }

    /// Extract the system prompt from messages (Anthropic uses a top-level `system` field).
    fn extract_system(messages: &[Message]) -> Option<String> {
        for msg in messages {
            if let Message::System { content } = msg {
                return Some(content.clone());
            }
        }
        None
    }

    /// Convert messages to Anthropic format, excluding system messages.
    ///
    /// Consecutive `Tool` messages are merged into a single `user` message
    /// with multiple `tool_result` content blocks, since Anthropic rejects
    /// consecutive same-role messages.
    fn convert_messages(messages: &[Message]) -> Vec<serde_json::Value> {
        let mut result: Vec<serde_json::Value> = Vec::new();

        for msg in messages {
            match msg {
                Message::System { .. } => {}
                Message::User { content } => {
                    result.push(serde_json::json!({
                        "role": "user",
                        "content": content,
                    }));
                }
                Message::Assistant { content, tool_calls } => {
                    let mut blocks: Vec<serde_json::Value> = Vec::new();
                    if !content.is_empty() {
                        blocks.push(serde_json::json!({
                            "type": "text",
                            "text": content,
                        }));
                    }
                    if let Some(tcs) = tool_calls {
                        for tc in tcs {
                            let input: serde_json::Value =
                                serde_json::from_str(&tc.arguments).unwrap_or(serde_json::json!({}));
                            blocks.push(serde_json::json!({
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": input,
                            }));
                        }
                    }
                    result.push(serde_json::json!({
                        "role": "assistant",
                        "content": blocks,
                    }));
                }
                Message::Tool { tool_call_id, content } => {
                    let block = serde_json::json!({
                        "type": "tool_result",
                        "tool_use_id": tool_call_id,
                        "content": content,
                    });
                    // Merge into previous user message if it contains tool_result blocks
                    if let Some(last) = result.last_mut() {
                        if last.get("role").and_then(|r| r.as_str()) == Some("user") {
                            if let Some(arr) = last.get_mut("content").and_then(|c| c.as_array_mut()) {
                                if arr.iter().any(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_result")) {
                                    arr.push(block);
                                    continue;
                                }
                            }
                        }
                    }
                    result.push(serde_json::json!({
                        "role": "user",
                        "content": [block],
                    }));
                }
            }
        }

        result
    }

    fn build_payload(
        &self,
        messages: &[Message],
        tools: &[serde_json::Value],
    ) -> serde_json::Value {
        let effort = self
            .reasoning_effort
            .as_deref()
            .map(|e| e.trim().to_lowercase())
            .unwrap_or_default();
        let use_thinking = matches!(effort.as_str(), "low" | "medium" | "high" | "xhigh" | "max");

        let mut payload = serde_json::json!({
            "model": self.model,
            "max_tokens": self.effective_max_tokens(),
            "messages": Self::convert_messages(messages),
            "stream": true,
        });

        if let Some(system) = Self::extract_system(messages) {
            payload["system"] = serde_json::json!(system);
        }

        if !tools.is_empty() {
            payload["tools"] = serde_json::Value::Array(tools.to_vec());
        }

        if self.is_adaptive_model() {
            // Omitting `thinking` runs adaptive on 5.x and no thinking on 4.6-4.8.
            if use_thinking {
                payload["thinking"] = serde_json::json!({"type": "adaptive"});
                payload["output_config"] = serde_json::json!({"effort": effort});
            }
        } else if use_thinking {
            let budget: u64 = match effort.as_str() {
                "low" => 1024,
                "medium" => 4096,
                _ => 8192,
            };
            let max_tokens = if self.max_tokens <= budget {
                budget + 8192
            } else {
                self.max_tokens
            };
            payload["max_tokens"] = serde_json::json!(max_tokens);
            payload["thinking"] = serde_json::json!({
                "type": "enabled",
                "budget_tokens": budget,
            });
            // Thinking is incompatible with temperature
        } else {
            payload["temperature"] = serde_json::json!(0.0);
        }

        payload
    }
}

#[async_trait::async_trait]
impl BaseModel for AnthropicModel {
    async fn chat(
        &self,
        messages: &[Message],
        tools: &[serde_json::Value],
    ) -> anyhow::Result<ModelTurn> {
        let noop = |_: DeltaEvent| {};
        let cancel = CancellationToken::new();
        self.chat_stream(messages, tools, &noop, &cancel).await
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: &[serde_json::Value],
        on_delta: &(dyn Fn(DeltaEvent) + Send + Sync),
        cancel: &CancellationToken,
    ) -> anyhow::Result<ModelTurn> {
        let url = format!("{}/messages", self.base_url.trim_end_matches('/'));
        let payload = self.build_payload(messages, tools);

        let request = self
            .client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("Content-Type", "application/json");

        let mut es = request.json(&payload).eventsource()?;

        let mut text = String::new();
        let mut thinking = String::new();
        let mut input_tokens: u64 = 0;
        let mut output_tokens: u64 = 0;
        let mut truncated = false;
        let mut stop_reason: Option<String> = None;

        // Track content blocks by index for tool calls
        struct BlockState {
            block_type: String,
            tool_id: String,
            tool_name: String,
            input_json: String,
        }
        let mut blocks: std::collections::HashMap<u64, BlockState> = std::collections::HashMap::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();

        use futures::StreamExt;
        loop {
            if cancel.is_cancelled() {
                es.close();
                return Err(anyhow!("Cancelled"));
            }

            let event = tokio::select! {
                _ = cancel.cancelled() => {
                    es.close();
                    return Err(anyhow!("Cancelled"));
                }
                ev = tokio::time::timeout(
                    std::time::Duration::from_secs(120),
                    es.next(),
                ) => match ev {
                    Ok(inner) => inner,
                    Err(_) => {
                        es.close();
                        return Err(anyhow!("SSE stream timed out (no data for 120s)"));
                    }
                },
            };

            let event = match event {
                Some(Ok(ev)) => ev,
                Some(Err(reqwest_eventsource::Error::StreamEnded)) => break,
                Some(Err(e)) => {
                    es.close();
                    return Err(anyhow!("SSE stream error: {e}"));
                }
                None => break,
            };

            match event {
                Event::Open => {}
                Event::Message(msg) => {
                    let data: serde_json::Value = serde_json::from_str(&msg.data)
                        .with_context(|| format!("Failed to parse SSE chunk: {}", &msg.data))?;

                    let msg_type = data
                        .get("type")
                        .and_then(|t| t.as_str())
                        .unwrap_or(&msg.event);

                    match msg_type {
                        "message_start" => {
                            if let Some(usage) = data.pointer("/message/usage") {
                                if let Some(it) = usage.get("input_tokens").and_then(|v| v.as_u64()) {
                                    input_tokens = it;
                                }
                            }
                        }

                        "content_block_start" => {
                            let idx = data.get("index").and_then(|i| i.as_u64()).unwrap_or(0);
                            let block = data.get("content_block").unwrap_or(&serde_json::Value::Null);
                            let btype = block.get("type").and_then(|t| t.as_str()).unwrap_or("text");

                            let state = match btype {
                                "tool_use" => {
                                    let name = block.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
                                    let id = block.get("id").and_then(|i| i.as_str()).unwrap_or("").to_string();
                                    if !name.is_empty() {
                                        on_delta(DeltaEvent {
                                            kind: DeltaKind::ToolCallStart,
                                            text: name.clone(),
                                        });
                                    }
                                    BlockState {
                                        block_type: "tool_use".to_string(),
                                        tool_id: id,
                                        tool_name: name,
                                        input_json: String::new(),
                                    }
                                }
                                "thinking" => BlockState {
                                    block_type: "thinking".to_string(),
                                    tool_id: String::new(),
                                    tool_name: String::new(),
                                    input_json: String::new(),
                                },
                                _ => BlockState {
                                    block_type: "text".to_string(),
                                    tool_id: String::new(),
                                    tool_name: String::new(),
                                    input_json: String::new(),
                                },
                            };
                            blocks.insert(idx, state);
                        }

                        "content_block_delta" => {
                            let idx = data.get("index").and_then(|i| i.as_u64()).unwrap_or(0);
                            let delta = match data.get("delta") {
                                Some(d) => d,
                                None => continue,
                            };
                            let delta_type = delta.get("type").and_then(|t| t.as_str()).unwrap_or("");

                            match delta_type {
                                "text_delta" => {
                                    if let Some(t) = delta.get("text").and_then(|t| t.as_str()) {
                                        if !t.is_empty() {
                                            text.push_str(t);
                                            on_delta(DeltaEvent {
                                                kind: DeltaKind::Text,
                                                text: t.to_string(),
                                            });
                                        }
                                    }
                                }
                                "thinking_delta" => {
                                    if let Some(t) = delta.get("thinking").and_then(|t| t.as_str()) {
                                        if !t.is_empty() {
                                            thinking.push_str(t);
                                            on_delta(DeltaEvent {
                                                kind: DeltaKind::Thinking,
                                                text: t.to_string(),
                                            });
                                        }
                                    }
                                }
                                "input_json_delta" => {
                                    if let Some(chunk) = delta.get("partial_json").and_then(|j| j.as_str()) {
                                        if !chunk.is_empty() {
                                            if let Some(block) = blocks.get_mut(&idx) {
                                                block.input_json.push_str(chunk);
                                            }
                                            on_delta(DeltaEvent {
                                                kind: DeltaKind::ToolCallArgs,
                                                text: chunk.to_string(),
                                            });
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }

                        "content_block_stop" => {
                            let idx = data.get("index").and_then(|i| i.as_u64()).unwrap_or(0);
                            if let Some(block) = blocks.get(&idx) {
                                if block.block_type == "tool_use" {
                                    tool_calls.push(ToolCall {
                                        id: block.tool_id.clone(),
                                        name: block.tool_name.clone(),
                                        arguments: block.input_json.clone(),
                                    });
                                }
                            }
                        }

                        "message_delta" => {
                            if let Some(r) = data.pointer("/delta/stop_reason").and_then(|r| r.as_str()) {
                                truncated = r == "max_tokens";
                                stop_reason = Some(r.to_string());
                            }
                            if let Some(usage) = data.get("usage") {
                                if let Some(ot) = usage.get("output_tokens").and_then(|v| v.as_u64()) {
                                    output_tokens = ot;
                                }
                            }
                        }

                        "error" => {
                            let err_msg = data
                                .pointer("/error/message")
                                .and_then(|m| m.as_str())
                                .unwrap_or("Unknown API error");
                            es.close();
                            return Err(anyhow!("Anthropic API error: {err_msg}"));
                        }

                        _ => {}
                    }
                }
            }
        }

        Ok(ModelTurn {
            text,
            thinking: if thinking.is_empty() { None } else { Some(thinking) },
            tool_calls,
            input_tokens,
            output_tokens,
            truncated,
            stop_reason,
        })
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn provider_name(&self) -> &str {
        "anthropic"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_model(model: &str, reasoning_effort: Option<&str>) -> AnthropicModel {
        AnthropicModel::new(
            model.to_string(),
            "https://api.anthropic.com/v1".to_string(),
            "sk-ant-test".to_string(),
            reasoning_effort.map(|s| s.to_string()),
        )
    }

    // ── is_adaptive_model ──

    #[test]
    fn test_is_adaptive_model() {
        for m in ["claude-opus-4-6", "claude-opus-4.6-20250610", "claude-sonnet-4-6", "claude-opus-4-8",
                  "claude-opus-5-5", "claude-sonnet-5", "claude-haiku-5-5", "claude-fable-5-2"] {
            assert!(make_model(m, None).is_adaptive_model(), "{m}");
        }
        for m in ["claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-1", "claude-3-7-sonnet"] {
            assert!(!make_model(m, None).is_adaptive_model(), "{m}");
        }
    }

    #[test]
    fn test_payload_new_model_never_sends_temperature() {
        let msgs = vec![Message::User { content: "Hi".to_string() }];
        let plain = make_model("claude-opus-5-5", None).build_payload(&msgs, &[]);
        assert!(plain.get("temperature").is_none());
        assert!(plain.get("thinking").is_none());
        let max = make_model("claude-opus-5-5", Some("max")).build_payload(&msgs, &[]);
        assert_eq!(max["thinking"]["type"], "adaptive");
        assert_eq!(max["output_config"]["effort"], "max");
    }

    // ── extract_system ──

    #[test]
    fn test_extract_system_present() {
        let msgs = vec![
            Message::System { content: "Be helpful.".to_string() },
            Message::User { content: "Hi".to_string() },
        ];
        assert_eq!(AnthropicModel::extract_system(&msgs), Some("Be helpful.".to_string()));
    }

    #[test]
    fn test_extract_system_absent() {
        let msgs = vec![Message::User { content: "Hi".to_string() }];
        assert_eq!(AnthropicModel::extract_system(&msgs), None);
    }

    // ── convert_messages ──

    #[test]
    fn test_convert_filters_system() {
        let msgs = vec![
            Message::System { content: "System prompt".to_string() },
            Message::User { content: "Hello".to_string() },
        ];
        let converted = AnthropicModel::convert_messages(&msgs);
        assert_eq!(converted.len(), 1); // System is filtered out
        assert_eq!(converted[0]["role"], "user");
    }

    #[test]
    fn test_convert_assistant_with_tool_calls() {
        let msgs = vec![Message::Assistant {
            content: "I'll check.".to_string(),
            tool_calls: Some(vec![ToolCall {
                id: "toolu_1".to_string(),
                name: "read_file".to_string(),
                arguments: r#"{"path":"test.txt"}"#.to_string(),
            }]),
        }];
        let converted = AnthropicModel::convert_messages(&msgs);
        assert_eq!(converted[0]["role"], "assistant");
        let content = converted[0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2); // text block + tool_use block
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[1]["type"], "tool_use");
        assert_eq!(content[1]["name"], "read_file");
        assert_eq!(content[1]["input"]["path"], "test.txt");
    }

    #[test]
    fn test_convert_tool_result() {
        let msgs = vec![Message::Tool {
            tool_call_id: "toolu_1".to_string(),
            content: "file contents here".to_string(),
        }];
        let converted = AnthropicModel::convert_messages(&msgs);
        assert_eq!(converted[0]["role"], "user");
        let content = converted[0]["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "tool_result");
        assert_eq!(content[0]["tool_use_id"], "toolu_1");
    }

    #[test]
    fn test_convert_merges_consecutive_tool_messages() {
        let msgs = vec![
            Message::Assistant {
                content: "Using tools.".to_string(),
                tool_calls: Some(vec![
                    ToolCall { id: "t1".into(), name: "read_file".into(), arguments: "{}".into() },
                    ToolCall { id: "t2".into(), name: "list_files".into(), arguments: "{}".into() },
                ]),
            },
            Message::Tool { tool_call_id: "t1".into(), content: "file1 contents".into() },
            Message::Tool { tool_call_id: "t2".into(), content: "file list".into() },
        ];
        let converted = AnthropicModel::convert_messages(&msgs);
        // Should be 2 messages: assistant + one merged user
        assert_eq!(converted.len(), 2, "consecutive Tool messages should merge into one user message");
        let user_content = converted[1]["content"].as_array().unwrap();
        assert_eq!(user_content.len(), 2, "merged user message should have 2 tool_result blocks");
        assert_eq!(user_content[0]["tool_use_id"], "t1");
        assert_eq!(user_content[1]["tool_use_id"], "t2");
    }

    // ── build_payload ──

    #[test]
    fn test_payload_no_thinking_has_temperature() {
        let model = make_model("claude-sonnet-4-5", None);
        let msgs = vec![
            Message::System { content: "System".to_string() },
            Message::User { content: "Hi".to_string() },
        ];
        let payload = model.build_payload(&msgs, &[]);
        assert_eq!(payload["temperature"], 0.0);
        assert_eq!(payload["system"], "System");
        assert_eq!(payload["stream"], true);
        assert!(payload.get("thinking").is_none());
    }

    #[test]
    fn test_payload_opus_46_adaptive_thinking() {
        let model = make_model("claude-opus-4-6", Some("high"));
        let msgs = vec![Message::User { content: "Hi".to_string() }];
        let payload = model.build_payload(&msgs, &[]);
        assert!(payload.get("temperature").is_none()); // No temperature with thinking
        assert_eq!(payload["thinking"]["type"], "adaptive");
        assert_eq!(payload["output_config"]["effort"], "high");
    }

    #[test]
    fn test_payload_older_model_enabled_thinking() {
        let model = make_model("claude-sonnet-4-5", Some("medium"));
        let msgs = vec![Message::User { content: "Hi".to_string() }];
        let payload = model.build_payload(&msgs, &[]);
        assert_eq!(payload["thinking"]["type"], "enabled");
        assert_eq!(payload["thinking"]["budget_tokens"], 4096);
    }

    #[test]
    fn test_payload_system_extracted_to_top_level() {
        let model = make_model("claude-sonnet-4-5", None);
        let msgs = vec![
            Message::System { content: "You are helpful.".to_string() },
            Message::User { content: "Test".to_string() },
        ];
        let payload = model.build_payload(&msgs, &[]);
        // System should be top-level, not in messages array
        assert_eq!(payload["system"], "You are helpful.");
        let messages = payload["messages"].as_array().unwrap();
        assert!(messages.iter().all(|m| m["role"] != "system"));
    }

    /// Live: spends API credits. Needs OPENPLANTER_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY.
    /// `cargo test -p op-core live_anthropic -- --ignored`
    #[tokio::test]
    #[ignore]
    async fn live_anthropic_new_models_tool_round_trip() {
        let key = std::env::var("OPENPLANTER_ANTHROPIC_API_KEY")
            .or_else(|_| std::env::var("ANTHROPIC_API_KEY"))
            .expect("no Anthropic key in env");
        let tools = crate::tools::defs::build_tool_defs("anthropic");
        for (model, effort) in [("claude-haiku-5-5", None), ("claude-haiku-5-5", Some("low"))] {
            let m = AnthropicModel::new(model.into(), "https://api.anthropic.com/v1".into(), key.clone(), effort.map(String::from));
            let mut msgs = vec![
                Message::System { content: "You are a file assistant.".into() },
                Message::User { content: "Read notes.txt and reply with only the secret word.".into() },
            ];
            let turn = m.chat(&msgs, &tools).await.unwrap();
            assert_eq!(turn.tool_calls.first().map(|t| t.name.as_str()), Some("read_file"), "{model}/{effort:?}: {}", turn.text);
            let tc = turn.tool_calls[0].clone();
            msgs.push(Message::Assistant { content: turn.text, tool_calls: Some(vec![tc.clone()]) });
            msgs.push(Message::Tool { tool_call_id: tc.id, content: "1: the secret word is PELICAN".into() });
            let turn = m.chat(&msgs, &tools).await.unwrap();
            assert!(turn.text.contains("PELICAN"), "{model}/{effort:?}: {}", turn.text);
        }
    }

    // ── model_name / provider_name ──

    #[test]
    fn test_model_name_and_provider() {
        let model = make_model("claude-opus-4-6", None);
        assert_eq!(model.model_name(), "claude-opus-4-6");
        assert_eq!(model.provider_name(), "anthropic");
    }
}
