//! No GPU or model load: the context handed to a GGUF `tokenizer.chat_template` and a small render of it.

use rusting_strata::jinja::JinjaTemplate;
use rusting_strata::serve::chat_request;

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
    assert_eq!(msgs[3]["tool_call_id"], "call_1");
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
