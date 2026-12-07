//! No GPU or model load: the context handed to a GGUF `tokenizer.chat_template` and a small render of it.

use rusting_strata::chat::Template;
use rusting_strata::jinja::JinjaTemplate;
use rusting_strata::serve::chat_request;
use serde_json::json;

/// Issue 42: an external template controls *prompt rendering* only. Rendering the recorded Qwen3.8 "sharp"
/// request through the real request parser with `/apply-template`'s defaults reproduces the recorded prompt
/// byte for byte. The reply parser is the built-in one selected from the GGUF (this fixture's format is XML);
/// it is paired explicitly here and is never inferred from the external file.
#[test]
fn qwen38_sharp_request_renders_byte_identically_to_recorded_apply_template() {
    let parser = Template::detect(None); // no GGUF chat template → the XML family
    assert!(matches!(parser, Template::Xml), "the fixture's reply format is XML");

    let req = chat_request(include_bytes!("data/qwen38-sharp.context.json")).unwrap();
    let tpl = JinjaTemplate::new(include_str!("data/qwen38-sharp.jinja")).unwrap();
    // `/apply-template` renders with thinking on, earlier thinking preserved, and the generation prompt added
    // unless the body sets add_generation_prompt=false (src/main.rs, /apply-template route).
    let ctx = req.jinja_context(true, true, true).unwrap();
    let actual = tpl.render(&ctx).unwrap();
    let expected = include_str!("data/qwen38-sharp.prompt.txt");
    assert_eq!(actual.as_bytes(), expected.as_bytes(), "external template prompt must match the recorded render");
}

const BODY: &str = r#"{
  "messages": [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "", "reasoning_content": "hmm",
     "tool_calls": [{"id": "call_1", "type": "function",
                     "function": {"name": "calc", "arguments": "{\"x\":1}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "2"}
  ],
  "tools": [
    {"type": "function", "function": {"name": "calc", "description": "math",
     "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "noop",
     "parameters": {"type": "object", "properties": {}}}, "strict": true}
  ],
  "chat_template_kwargs": {
    "reasoning_effort": "high", "terse": true, "arrow_memory": 7, "status_line": "short",
    "enable_thinking": false
  },
  "reasoning_effort": "xhigh"
}"#;

#[test]
fn context_flattens_kwargs_tools_and_generation_prompt() {
    let req = chat_request(BODY.as_bytes()).unwrap();
    let ctx = req.jinja_context(true, true, true).unwrap();

    // Every kwarg is at the top level, not only the ones the built-in renderer reads.
    assert_eq!(ctx["terse"], serde_json::json!(true));
    assert_eq!(ctx["arrow_memory"], serde_json::json!(7));
    assert_eq!(ctx["status_line"], serde_json::json!("short"));
    // The request wins over the server flags; a top-level reasoning_effort wins over the kwarg.
    assert_eq!(ctx["enable_thinking"], serde_json::json!(false));
    assert_eq!(ctx["preserve_thinking"], serde_json::json!(true));
    assert_eq!(ctx["reasoning_effort"], serde_json::json!("xhigh"));
    assert_eq!(ctx["add_generation_prompt"], serde_json::json!(true));

    let msgs = ctx["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(msgs[1]["content"], "hi");
    assert_eq!(msgs[2]["reasoning_content"], "hmm");
    assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], "calc");
    assert_eq!(
        msgs[2]["tool_calls"][0]["function"]["arguments"],
        serde_json::json!({"x": 1})
    );
    // Issue #41: the assistant call ID reaches the template unchanged and matches its tool result.
    assert_eq!(msgs[2]["tool_calls"][0]["id"], "call_1");
    assert_eq!(msgs[2]["tool_calls"][0]["id"], msgs[3]["tool_call_id"]);
    assert_eq!(ctx["tools"][0]["function"]["name"], "calc");
    // The GGUF template receives the tools as the client sent them, not the built-in renderer's normalized copy.
    assert_eq!(ctx["tools"][1]["strict"], serde_json::json!(true));
    assert!(ctx["tools"][1]["function"].get("description").is_none());
}

#[test]
fn prefix_context_turns_off_the_generation_prompt() {
    let req = chat_request(BODY.as_bytes()).unwrap();
    let ctx = req.jinja_context(true, true, false).unwrap();
    assert_eq!(ctx["add_generation_prompt"], serde_json::json!(false));
    // The rest of the context is the same, so the rendered strings share a prefix.
    assert_eq!(
        ctx["messages"],
        req.jinja_context(true, true, true).unwrap()["messages"]
    );
}

#[test]
fn template_sees_the_flattened_context() {
    let tpl = JinjaTemplate::new(
        "{{ enable_thinking }}|{{ reasoning_effort }}|{{ messages|length }}|\
        {{ add_generation_prompt }}|{{ tools[0].function.name }}|{{ terse }}",
    )
    .unwrap();
    let req = chat_request(BODY.as_bytes()).unwrap();
    assert_eq!(
        tpl.render(&req.jinja_context(true, true, true).unwrap())
            .unwrap(),
        "False|xhigh|4|True|calc|True"
    );
}

/// A follow-up request body: an assistant message with the given call IDs and one matching tool result each.
fn history_body(calls: &[(&str, &str, &str)], results: &[(&str, &str)]) -> Vec<u8> {
    let calls = calls.iter().map(|(id, name, args)| json!({
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": args},
    })).collect::<Vec<_>>();
    let mut messages = vec![
        json!({"role": "user", "content": "do the work"}),
        json!({"role": "assistant", "content": "", "tool_calls": calls}),
    ];
    for (id, content) in results {
        messages.push(json!({"role": "tool", "tool_call_id": id, "content": content}));
    }
    serde_json::to_vec(&json!({"messages": messages})).unwrap()
}

/// Every supplied ID must reach Jinja byte-for-byte and match the tool result that answers it.
fn assert_call_ids(body: &[u8], expected: &[&str]) {
    let ctx = chat_request(body).unwrap().jinja_context(true, true, true).unwrap();
    let msgs = ctx["messages"].as_array().unwrap();
    let calls = msgs[1]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), expected.len());
    for (i, id) in expected.iter().enumerate() {
        assert_eq!(calls[i]["id"].as_str().unwrap(), *id, "assistant call {i}");
        assert_eq!(msgs[2 + i]["role"], "tool");
        assert_eq!(msgs[2 + i]["tool_call_id"].as_str().unwrap(), *id, "tool result {i}");
    }
}

#[test]
fn supplied_non_index_call_ids_survive_follow_up_requests() {
    // A normal (non-streamed) completion returned three calls whose IDs do not match their positions.
    let normal = history_body(
        &[("alpha-7", "calc", r#"{"x":1}"#), ("beta-42", "noop", "{}"), ("call_1", "lookup", r#"{"q":"k"}"#)],
        &[("alpha-7", "a"), ("beta-42", "b"), ("call_1", "c")],
    );
    assert_call_ids(&normal, &["alpha-7", "beta-42", "call_1"]);

    // A streamed completion emits `call_{request}_{index}` IDs; the client rebuilds the assistant message
    // from the deltas and sends it back with one matching tool result per call.
    let streamed = history_body(
        &[("call_914_0", "calc", r#"{"x":2}"#), ("call_914_1", "noop", "{}")],
        &[("call_914_0", "a"), ("call_914_1", "b")],
    );
    assert_call_ids(&streamed, &["call_914_0", "call_914_1"]);
}

#[test]
fn absent_call_ids_use_the_stable_zero_based_fallback() {
    let body = r#"{"messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":"","tool_calls":[
          {"type":"function","function":{"name":"a","arguments":"{}"}},
          {"type":"function","function":{"name":"b","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"call_0","content":"a"},
        {"role":"tool","tool_call_id":"call_1","content":"b"}
      ]}"#;
    let ctx = chat_request(body.as_bytes()).unwrap().jinja_context(true, true, true).unwrap();
    let msgs = ctx["messages"].as_array().unwrap();
    assert_eq!(msgs[1]["tool_calls"][0]["id"], "call_0");
    assert_eq!(msgs[1]["tool_calls"][1]["id"], "call_1");

    // A supplied ID is never renamed, even when a later call has none: the fallback is by position.
    let mixed = r#"{"messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":"","tool_calls":[
          {"id":"keep-me","type":"function","function":{"name":"a","arguments":"{}"}},
          {"type":"function","function":{"name":"b","arguments":"{}"}}]}]}"#;
    let ctx = chat_request(mixed.as_bytes()).unwrap().jinja_context(true, true, true).unwrap();
    let calls = ctx["messages"][1]["tool_calls"].as_array().unwrap();
    assert_eq!(calls[0]["id"], "keep-me");
    assert_eq!(calls[1]["id"], "call_1");
}
