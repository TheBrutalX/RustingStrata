//! Generic renderer for a GGUF's `tokenizer.chat_template`, using MiniJinja.
//!
//! llama.cpp executes the template from the model file (`--jinja`). Some families (notably the Qwen3.8
//! "sharp"/"froggeric" custom templates) use a handful of Python string methods that Jinja2 has but MiniJinja
//! does not: `startswith`, `endswith`, `split`, `lstrip`, `rstrip`, plus indexing/slicing the result of
//! `split`. [`preprocess`] rewrites those to MiniJinja tests/filters, and [`environment`] registers
//! the equivalents. With those shims the rendered prompt is byte-identical to llama-server's
//! `/apply-template` for the same context (provided `serde_json` preserves object key order so
//! `tool | tojson` emits the same JSON as llama.cpp).

use anyhow::{Context, Result};
use minijinja::value::{Serde, ValueKind, from_args};
use minijinja::{Environment, Error, ErrorKind, Value};

const TEMPLATE_NAME: &str = "chat";

/// A compiled-source chat template.
///
/// The source is preprocessed and compiled once in [`JinjaTemplate::new`]; rendering only looks up the
/// already compiled template, so the environment is not rebuilt per request. The preprocessed source is
/// owned by the environment, so the struct is cheap to clone and can be shared behind an `Arc`.
#[derive(Clone, Debug)]
pub struct JinjaTemplate {
    env: Environment<'static>,
}

impl JinjaTemplate {
    pub fn new(source: &str) -> Result<Self> {
        let source = preprocess(source);
        let mut env = environment();
        env.add_template_owned(TEMPLATE_NAME.to_string(), source)
            .with_context(|| format!("compile chat template ({TEMPLATE_NAME})"))?;
        // `add_template` already parses, but make sure lookups fail here (at construction) rather than
        // on the first chat request if the environment is ever changed.
        env.get_template(TEMPLATE_NAME)
            .with_context(|| format!("look up chat template ({TEMPLATE_NAME})"))?;
        Ok(Self { env })
    }

    /// Render the template with a context shaped like llama.cpp's: `messages`, `tools` and the request's
    /// `chat_template_kwargs` flattened at the top level (`enable_thinking`, `preserve_thinking`,
    /// `reasoning_effort`, `add_generation_prompt`, ...). Unknown keys are passed through untouched and
    /// simply ignored by the template, just like llama.cpp's context.
    pub fn render(&self, ctx: &serde_json::Value) -> Result<String> {
        let template = self
            .env
            .get_template(TEMPLATE_NAME)
            .with_context(|| format!("look up chat template ({TEMPLATE_NAME})"))?;
        template
            .render(Value::from(Serde(ctx)))
            .context("render chat template")
    }
}

fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    // The template calls raise_exception on malformed content; surface it as a render error.
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<(), Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        },
    );
    // Qwen3.8 templates call `.items()` on tool-call argument maps; MiniJinja exposes `|items` instead.
    // Qwen4's reference template also calls Python's `.get(key)` on maps; MiniJinja's `get_item`
    // returns undefined for a missing key, which is what the template's `default`/falsy checks want.
    env.set_unknown_method_callback(|state, value, method, args| {
        if value.kind() == ValueKind::Map && method == "items" {
            let _: () = from_args(args)?;
            state.apply_filter("items", &[value.clone()])
        } else if value.kind() == ValueKind::Map && method == "get" && (1..=2).contains(&args.len()) {
            let item = value.get_item(&args[0])?;
            if args.len() == 2 && item.is_undefined() {
                Ok(args[1].clone())
            } else {
                Ok(item)
            }
        } else {
            Err(Error::from(ErrorKind::UnknownMethod))
        }
    });
    env.add_test("startingwith", |v: String, p: String| v.starts_with(&p));
    env.add_test("endingwith", |v: String, p: String| v.ends_with(&p));
    env.add_filter("splitstr", |v: String, sep: String| -> Vec<String> {
        v.split(&sep).map(str::to_string).collect()
    });
    env.add_filter("lstripstr", |v: String, chars: String| -> String {
        v.trim_start_matches(|c| chars.contains(c)).to_string()
    });
    env.add_filter("rstripstr", |v: String, chars: String| -> String {
        v.trim_end_matches(|c| chars.contains(c)).to_string()
    });
    env.add_filter("at", |v: Vec<String>, i: i64| -> String {
        let j = if i < 0 { v.len() as i64 + i } else { i };
        if j < 0 || j as usize >= v.len() {
            String::new()
        } else {
            v[j as usize].clone()
        }
    });
    env.add_filter("slice_to", |v: Vec<String>, n: usize| -> Vec<String> {
        v.into_iter().take(n).collect()
    });
    env.add_filter("slice_from", |v: Vec<String>, n: usize| -> Vec<String> {
        v.into_iter().skip(n).collect()
    });
    env.add_filter("slice_tail", |v: Vec<String>, n: usize| -> Vec<String> {
        let skip = v.len().saturating_sub(n);
        v.into_iter().skip(skip).collect()
    });
    env.add_filter(
        "slice_range",
        |v: Vec<String>, a: usize, b: usize| -> Vec<String> {
            v.into_iter().skip(a).take(b.saturating_sub(a)).collect()
        },
    );
    env
}

/// Rewrite Python string methods into MiniJinja tests/filters. Indexing or slicing directly after a filter is
/// not valid MiniJinja syntax (`x|splitstr(' ')[0]`), so those become `|at(0)` / `|slice_to(2)` etc. The pass
/// repeats until stable to handle chained splits. Templates with none of these methods are left untouched.
/// Python's `[-N:]` takes the last N entries; MiniJinja's `|slice_from` needs a non-negative start.
fn slice_from_expr(start: &str) -> String {
    if let Some(n) = start.strip_prefix('-') {
        format!("|slice_tail({n})")
    } else {
        format!("|slice_from({start})")
    }
}

/// Rewrite transformers' `generation` / `endgeneration` block tags into a transparent MiniJinja
/// `if true` / `endif` pair. Only the tag name changes: the `{%-` / `-%}` markers and any whitespace
/// around them are kept byte for byte, so whitespace control is unchanged. The body is rendered
/// verbatim, matching jinja2's generation extension (whose `_run` returns `caller()`).
fn rewrite_generation_blocks(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut pos = 0;
    while let Some(rel) = src[pos..].find("{%") {
        let start = pos + rel;
        let Some(rel_end) = src[start + 2..].find("%}") else {
            break; // unclosed statement: leave the remainder untouched
        };
        let end = start + 2 + rel_end + 2;
        let inner = &src[start + 2..end - 2];
        let tag = inner.trim().trim_start_matches('-').trim_end_matches('-').trim();
        let replacement = match tag {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        if let Some(replacement) = replacement {
            let at = inner.find(tag).expect("tag is inside the statement");
            out.push_str(&src[pos..start + 2]); // "{%"
            out.push_str(&inner[..at]);
            out.push_str(replacement);
            out.push_str(&inner[at + tag.len()..]);
            out.push_str(&src[end - 2..end]); // "%}"
        } else {
            out.push_str(&src[pos..end]);
        }
        pos = end;
    }
    out.push_str(&src[pos..]);
    out
}

fn preprocess(src: &str) -> String {
    let src = rewrite_generation_blocks(src);

    const PYTHON_METHODS: [&str; 5] = [
        ".startswith(",
        ".endswith(",
        ".split(",
        ".lstrip(",
        ".rstrip(",
    ];
    if !PYTHON_METHODS.iter().any(|method| src.contains(method)) {
        return src;
    }
    let mut s = src
        .replace(".startswith(", " is startingwith(")
        .replace(".endswith(", " is endingwith(")
        .replace(".split(", "|splitstr(")
        .replace(".lstrip(", "|lstripstr(")
        .replace(".rstrip(", "|rstripstr(");
    loop {
        let next = rewrite_split_indices(&s);
        if next == s {
            return s;
        }
        s = next;
    }
}

fn rewrite_split_indices(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pos = 0;
    let b = s.as_bytes();
    while let Some(rel) = s[pos..].find("|splitstr(") {
        let j = pos + rel;
        out.push_str(&s[pos..j]);
        let mut k = j + "|splitstr(".len();
        let mut depth = 1i32;
        let mut quote = None;
        while k < b.len() && depth > 0 {
            let c = b[k];
            if let Some(q) = quote {
                if c == q {
                    quote = None;
                }
            } else if c == b'\'' || c == b'"' {
                quote = Some(c);
            } else if c == b'(' {
                depth += 1;
            } else if c == b')' {
                depth -= 1;
            }
            k += 1;
        }
        out.push_str(&s[j..k]);
        if k >= b.len() || b[k] != b'[' {
            pos = k;
            continue;
        }
        // Leave malformed input alone rather than swallowing the rest of the template.
        let Some(rel_end) = s[k + 1..].find(']') else {
            out.push_str(&s[k..]);
            pos = b.len();
            continue;
        };
        let e = k + 1 + rel_end;
        let idx = s[k + 1..e].trim();
        let filter = if let Some(rest) = idx.strip_prefix(':') {
            let rest = rest.trim();
            if rest.is_empty() {
                None
            } else {
                Some(format!("|slice_to({rest})"))
            }
        } else if let Some(a) = idx.strip_suffix(':') {
            let a = a.trim();
            if a.is_empty() {
                None
            } else {
                Some(slice_from_expr(a))
            }
        } else if let Some((a, z)) = idx.split_once(':') {
            let (a, z) = (a.trim(), z.trim());
            match (a.is_empty(), z.is_empty()) {
                (true, true) => None,
                (true, false) => Some(format!("|slice_to({z})")),
                (false, true) => Some(slice_from_expr(a)),
                (false, false) => Some(format!("|slice_range({a},{z})")),
            }
        } else {
            Some(format!("|at({idx})"))
        };
        if let Some(filter) = filter {
            out.push_str(&filter);
        }
        pos = e + 1;
    }
    out.push_str(&s[pos..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_python_string_methods_and_chained_indices() {
        let src = "{%- set x = a.split(' ')[0].split('-')[-1] %}{{ a.startswith('x') }}{{ a|splitstr(' ')[:2]|join(',') }}";
        let out = preprocess(src);
        assert!(out.contains(" is startingwith('x')"), "{out}");
        assert!(
            out.contains("|splitstr(' ')|at(0)|splitstr('-')|at(-1)"),
            "{out}"
        );
        assert!(
            out.contains("|splitstr(' ')|slice_to(2)|join(',')"),
            "{out}"
        );
    }

    #[test]
    fn leaves_shim_free_templates_untouched() {
        let src = "{{ 'plain' }} {{ unknown_kwarg is defined }}";
        assert_eq!(preprocess(src), src);
    }

    #[test]
    fn negative_slice_tail_works() {
        let tpl = JinjaTemplate::new("{{ xs.split('/')[-2:]|join('/') }}").unwrap();
        let ctx = serde_json::json!({"xs": "a/b/c/d"});
        assert_eq!(tpl.render(&ctx).unwrap(), "c/d");
    }

    #[test]
    fn map_items_method_works() {
        let tpl = JinjaTemplate::new("{% for k, v in a.items() %}{{ k }}={{ v }};{% endfor %}").unwrap();
        let ctx = serde_json::json!({"a": {"x": 1, "y": "z"}});
        assert_eq!(tpl.render(&ctx).unwrap(), "x=1;y=z;");
    }

    #[test]
    fn map_get_method_works_with_and_without_default() {
        let tpl = JinjaTemplate::new("{{ a.get('x') }}|{{ a.get('y', 'd') }}|{{ a.get('x', 'd') }}")
            .unwrap();
        let ctx = serde_json::json!({"a": {"x": 1}});
        assert_eq!(tpl.render(&ctx).unwrap(), "1|d|1");
    }

    #[test]
    fn renders_context_with_compatibility_filters() {
        let tpl = JinjaTemplate::new("{{ text.startswith('a') }} {{ text.endswith('z') }} {{ text.split('-')[1] }} {{ text.split('-')[:2]|join('+') }}").unwrap();
        let ctx = serde_json::json!({"text": "abc-def-z"});
        assert_eq!(tpl.render(&ctx).unwrap(), "True True def abc+def");
    }

    #[test]
    fn generation_block_is_transparent_and_preserves_whitespace_control() {
        let src = "a \n {%- generation -%} \n {{ body }} \n {%- endgeneration -%} \n z";
        let tpl = JinjaTemplate::new(src).unwrap();
        assert_eq!(tpl.render(&serde_json::json!({"body": "B"})).unwrap(), "aBz");
    }
}
