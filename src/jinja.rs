//! Generic renderer for a GGUF's `tokenizer.chat_template`, using MiniJinja.
//!
//! llama.cpp executes the template from the model file (`--jinja`). Some families (notably the Qwen3.8
//! "sharp"/"froggeric" custom templates) use a handful of Python string methods that Jinja2 has but MiniJinja
//! does not: `startswith`, `endswith`, `split`, `lstrip`, `rstrip`, plus indexing/slicing the result of
//! `split`. [`preprocess`] rewrites those to MiniJinja tests/filters, and [`JinjaTemplate::render`] registers
//! the equivalents. With those shims the rendered prompt is byte-identical to llama-server's
//! `/apply-template` for the same context.

use anyhow::{Context, Result};
use minijinja::value::Serde;
use minijinja::{Environment, Error, ErrorKind, Value};

/// A compiled-source chat template. The source is preprocessed once; the environment is built per render so the
/// struct is cheap to store and can be shared behind an `Arc`.
#[derive(Clone, Debug)]
pub struct JinjaTemplate {
    source: String,
}

impl JinjaTemplate {
    pub fn new(source: &str) -> Result<Self> {
        let source = preprocess(source);
        // Fail early on templates we cannot compile, rather than on the first chat request.
        let mut env = environment()?;
        env.add_template("chat", &source).context("compile chat template")?;
        Ok(Self { source })
    }

    /// Render the template with a context shaped like llama.cpp's: `messages`, `tools` and the request's
    /// `chat_template_kwargs` flattened at the top level (`enable_thinking`, `preserve_thinking`,
    /// `reasoning_effort`, `add_generation_prompt`, ...).
    pub fn render(&self, ctx: &serde_json::Value) -> Result<String> {
        let mut env = environment()?;
        env.add_template("chat", &self.source).context("compile chat template")?;
        let t = env.get_template("chat").context("get chat template")?;
        t.render(Value::from(Serde(ctx))).context("render chat template")
    }
}

fn environment() -> Result<Environment<'static>> {
    let mut env = Environment::new();
    // The template calls raise_exception on malformed content; surface it as a render error.
    env.add_function("raise_exception", |msg: String| -> std::result::Result<(), Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg))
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
        if j < 0 || j as usize >= v.len() { String::new() } else { v[j as usize].clone() }
    });
    env.add_filter("slice_to", |v: Vec<String>, n: usize| -> Vec<String> {
        v.into_iter().take(n).collect()
    });
    env.add_filter("slice_from", |v: Vec<String>, n: usize| -> Vec<String> {
        v.into_iter().skip(n).collect()
    });
    env.add_filter("slice_range", |v: Vec<String>, a: usize, b: usize| -> Vec<String> {
        v.into_iter().skip(a).take(b.saturating_sub(a)).collect()
    });
    Ok(env)
}

/// Rewrite Python string methods into MiniJinja tests/filters. Indexing or slicing directly after a filter is
/// not valid MiniJinja syntax (`x|splitstr(' ')[0]`), so those become `|at(0)` / `|slice_to(2)` etc. The pass
/// repeats until stable to handle chained splits.
fn preprocess(src: &str) -> String {
    let mut s = src.replace(".startswith(", " is startingwith(")
        .replace(".endswith(", " is endingwith(")
        .replace(".split(", "|splitstr(")
        .replace(".lstrip(", "|lstripstr(")
        .replace(".rstrip(", "|rstripstr(");
    loop {
        let next = rewrite_split_indices(&s);
        if next == s { return s; }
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
                if c == q { quote = None; }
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
        if k < b.len() && b[k] == b'[' {
            let e = s[k..].find(']').map_or(b.len(), |x| k + x);
            let idx = s[k + 1..e].trim();
            let filter = if let Some(rest) = idx.strip_prefix(':') {
                format!("|slice_to({})", rest.trim())
            } else if let Some(a) = idx.strip_suffix(':') {
                format!("|slice_from({})", a.trim())
            } else if let Some((a, z)) = idx.split_once(':') {
                format!("|slice_range({},{})", a.trim(), z.trim())
            } else {
                format!("|at({idx})")
            };
            out.push_str(&filter);
            pos = e + 1;
        } else {
            pos = k;
        }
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
        assert!(out.contains("|splitstr(' ')|at(0)|splitstr('-')|at(-1)"), "{out}");
        assert!(out.contains("|splitstr(' ')|slice_to(2)|join(',')"), "{out}");
    }

    #[test]
    fn renders_context_with_compatibility_filters() {
        let tpl = JinjaTemplate::new("{{ text.startswith('a') }} {{ text.endswith('z') }} {{ text.split('-')[1] }} {{ text.split('-')[:2]|join('+') }}").unwrap();
        let ctx = serde_json::json!({"text": "abc-def-z"});
        assert_eq!(tpl.render(&ctx).unwrap(), "false true def abc+def");
    }
}
