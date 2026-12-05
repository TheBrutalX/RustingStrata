//! Parity and behaviour tests for the MiniJinja-backed `tokenizer.chat_template` renderer.
//!
//! The fixtures are captured from an Ornith (Qwen3.8 "sharp") GGUF and from llama-server's
//! `POST /apply-template` for the same context, so this test needs no model or server to run.

use rusting_strata::jinja::JinjaTemplate;
use serde_json::{Value, json};

/// Byte-exact parity with llama-server's `/apply-template`.
///
/// `serde_json/preserve_order` is enabled in Cargo.toml so `{{ tool | tojson }}` emits object keys in
/// insertion order, matching llama-server byte for byte (4,799 bytes).
#[test]
fn qwen38_sharp_matches_llama_server_apply_template() {
    let template = include_str!("data/qwen38-sharp.jinja");
    let ctx: Value = serde_json::from_str(include_str!("data/qwen38-sharp.context.json")).unwrap();
    let expected = include_str!("data/qwen38-sharp.prompt.txt");

    let tpl = JinjaTemplate::new(template).unwrap();
    let actual = tpl.render(&ctx).unwrap();

    assert_eq!(actual.as_bytes(), expected.as_bytes());
    assert_eq!(actual.len(), 4799);
}

#[test]
fn cybertiel_template_renders_with_minimal_context() {
    let tpl = JinjaTemplate::new(include_str!("data/cybertiel.jinja")).unwrap();
    let ctx = json!({
        "messages": [{"role": "user", "content": "hello"}],
        "add_generation_prompt": true,
    });
    let rendered = tpl.render(&ctx).expect("Cyber-Tiel template should render");
    assert!(rendered.contains("hello"), "{rendered}");
    assert!(!rendered.is_empty());
}

#[test]
fn chained_split_and_index_rewriting() {
    let tpl = JinjaTemplate::new(concat!(
        "{{ text.split(' ')[0].split('-')[-1] }}",
        "|{{ text.split(' ')[:2]|join(',') }}",
        "|{{ text.split(' ')[1:]|join(',') }}",
        "|{{ text.split(' ')[0:2]|join(',') }}",
        "|{{ text.split(' ')[:]|join(',') }}",
    ))
    .unwrap();
    let ctx = json!({"text": "alpha beta-gamma delta"});
    assert_eq!(
        tpl.render(&ctx).unwrap(),
        "alpha|alpha,beta-gamma|beta-gamma,delta|alpha,beta-gamma|alpha,beta-gamma,delta"
    );
}

#[test]
fn unknown_and_known_kwargs_are_passed_through() {
    let tpl =
        JinjaTemplate::new("{%- if flag %}known{% else %}absent{% endif %}|{{ mystery }}").unwrap();

    // Known kwargs steer the template; unknown ones are just extra JSON fields.
    assert_eq!(
        tpl.render(&json!({"flag": true, "mystery": "x"})).unwrap(),
        "known|x"
    );
    assert_eq!(
        tpl.render(&json!({"flag": true, "mystery": "x", "future_kwarg": {"a": [1, 2]}}))
            .unwrap(),
        "known|x"
    );
    assert_eq!(
        tpl.render(&json!({"flag": false, "mystery": "y"})).unwrap(),
        "absent|y"
    );
}

#[test]
fn template_without_python_shims_renders_untouched() {
    let tpl = JinjaTemplate::new("Hello {{ name }}!").unwrap();
    assert_eq!(
        tpl.render(&json!({"name": "world"})).unwrap(),
        "Hello world!"
    );
}

#[test]
fn compile_errors_name_the_template() {
    let err = JinjaTemplate::new("{% if %}").unwrap_err();
    assert!(
        format!("{err:#}").contains("chat template"),
        "unexpected error: {err:#}"
    );
}

/// Compile and render the full Qwen4 GGUF reference template through MiniJinja.
///
/// `{%- generation -%}` / `{%- endgeneration -%}` are a transformers extension. The shim keeps the
/// block body verbatim, so the rendered prompt is byte-identical to jinja2's output for the same
/// context (expected bytes recorded in `src/chat.rs` qwen4_tests, from `render_template.py`).
#[test]
fn qwen4_reference_template_renders_generation_block() {
    let tpl = JinjaTemplate::new(include_str!("../tools/qwen4_ref/template.jinja"))
        .expect("full Qwen4 reference template should compile");
    let ctx = json!({
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello.", "reasoning_content": "greet"},
            {"role": "user", "content": "Bye"},
        ],
        "enable_thinking": true,
        "preserve_thinking": true,
        "add_generation_prompt": true,
    });
    let expected = concat!(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
        "<|im_start|>system\nBe brief.<|im_end|>\n",
        "<|im_start|>user\nHi<|im_end|>\n",
        "<|im_start|>assistant\n<think>greet</think>Hello.<|im_end|>\n",
        "<|im_start|>user\nBye<|im_end|>\n",
        "<|im_start|>assistant\n<think>",
    );

    let rendered = tpl.render(&ctx).expect("Qwen4 reference template should render");
    assert_eq!(rendered, expected);
    // The generation delimiters are not emitted and the block body appears exactly once.
    assert!(!rendered.contains("generation"), "{rendered}");
    assert_eq!(rendered.matches("<think>greet</think>Hello.").count(), 1);
}
