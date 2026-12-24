//! Hierarchical sheet discovery for KiCad schematics.
//!
//! A `.kicad_sch` names each sub-sheet in a `(sheet ...)` form with a
//! `(property "Sheetfile" "<path>")` child (`"Sheet file"` in older
//! files). The path is relative to the directory of the schematic that
//! holds the sheet symbol, which is how kicad_monkey resolves it too.

use crate::error::BundleError;

/// One token of a KiCad S-expression.
enum Token<'a> {
    Open,
    Close,
    Atom(std::borrow::Cow<'a, str>),
}

/// Undo KiCad's string escapes (`\"`, `\\`, `\n`, `\t`, `\r`).
fn unescape(raw: &str) -> String {
    let mut text = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        let value = if ch == '\\' {
            match chars.next() {
                Some('n') => '\n',
                Some('t') => '\t',
                Some('r') => '\r',
                Some(other) => other,
                None => '\\',
            }
        } else {
            ch
        };
        text.push(value);
    }
    text
}

struct Lexer<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Lexer<'a> {
    fn quoted(&mut self) -> Result<Token<'a>, String> {
        let body = &self.text[self.at + 1..];
        let mut escaped = false;
        let end = body
            .char_indices()
            .find(|&(_, ch)| {
                let closes = !escaped && ch == '"';
                escaped = !escaped && ch == '\\';
                closes
            })
            .map(|(offset, _)| offset)
            .ok_or_else(|| "unterminated string".to_owned())?;
        self.at += end + 2;
        let raw = &body[..end];
        Ok(Token::Atom(if raw.contains('\\') {
            unescape(raw).into()
        } else {
            raw.into()
        }))
    }

    fn next_token(&mut self) -> Result<Option<Token<'a>>, String> {
        let rest = &self.text[self.at..];
        let trimmed = rest.trim_start();
        self.at += rest.len() - trimmed.len();
        let Some(first) = trimmed.chars().next() else {
            return Ok(None);
        };
        match first {
            '(' => {
                self.at += 1;
                Ok(Some(Token::Open))
            }
            ')' => {
                self.at += 1;
                Ok(Some(Token::Close))
            }
            '"' => self.quoted().map(Some),
            _ => {
                let length = trimmed
                    .find(|c: char| c.is_whitespace() || c == '(' || c == ')' || c == '"')
                    .unwrap_or(trimmed.len());
                self.at += length;
                Ok(Some(Token::Atom(trimmed[..length].into())))
            }
        }
    }
}

/// An open list: its head atom and, for sheet properties, its arguments.
struct Frame {
    head: Option<String>,
    collect: bool,
    args: Vec<String>,
}

fn sheet_file_of(frame: &Frame) -> Option<String> {
    match frame.args.as_slice() {
        [key, value, ..] if key == "Sheetfile" || key == "Sheet file" => Some(value.clone()),
        _ => None,
    }
}

fn on_atom(stack: &mut [Frame], atom: std::borrow::Cow<'_, str>) {
    let parent_is_sheet = stack.len() >= 2
        && stack
            .get(stack.len() - 2)
            .and_then(|frame| frame.head.as_deref())
            == Some("sheet");
    if let Some(frame) = stack.last_mut() {
        if frame.head.is_none() {
            frame.collect = atom == "property" && parent_is_sheet;
            frame.head = Some(atom.into_owned());
        } else if frame.collect && frame.args.len() < 2 {
            frame.args.push(atom.into_owned());
        }
    }
}

/// `Sheetfile` values of every sheet symbol in `text`, in file order.
pub fn sheet_references(path: &str, text: &str) -> Result<Vec<String>, BundleError> {
    let malformed = |message: String| BundleError::MalformedSchematic {
        path: path.to_owned(),
        message,
    };
    let mut lexer = Lexer { text, at: 0 };
    let mut stack: Vec<Frame> = Vec::new();
    let mut found = Vec::new();
    while let Some(token) = lexer.next_token().map_err(malformed)? {
        match token {
            Token::Open => stack.push(Frame {
                head: None,
                collect: false,
                args: Vec::new(),
            }),
            Token::Close => {
                let frame = stack
                    .pop()
                    .ok_or_else(|| malformed("unbalanced ')'".to_owned()))?;
                if frame.collect {
                    found.extend(sheet_file_of(&frame));
                }
            }
            Token::Atom(atom) => on_atom(&mut stack, atom),
        }
    }
    if !stack.is_empty() {
        return Err(malformed("unclosed '('".to_owned()));
    }
    Ok(found)
}

/// Resolve `reference` (relative to the directory of `parent`, both
/// `/`-separated project-relative paths) to a normalized project-relative
/// path. Absolute paths and paths that leave the project are rejected.
pub fn resolve_sheet(parent: &str, reference: &str) -> Result<String, BundleError> {
    let bad = || BundleError::BadSheetReference {
        parent: parent.to_owned(),
        reference: reference.to_owned(),
    };
    let reference = reference.replace('\\', "/");
    if reference.is_empty() || reference.starts_with('/') || reference.contains(':') {
        return Err(bad());
    }
    let mut parts: Vec<&str> = parent.split('/').collect();
    parts.pop();
    for part in reference.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop().ok_or_else(bad)?;
            }
            other => parts.push(other),
        }
    }
    Ok(parts.join("/"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT: &str = r#"(kicad_sch (version 20250114)
      (symbol (lib_id "Device:R") (property "Sheetfile" "not-a-sheet.kicad_sch"))
      (sheet (at 10 10) (size 20 20)
        (property "Sheetname" "Power")
        (property "Sheetfile" "sub/power.kicad_sch" (at 0 0 0)))
      (sheet (property "Sheet name" "Esc \"q\"")
        (property "Sheet file" "esc\\aped.kicad_sch")))"#;

    #[test]
    fn finds_sheet_files_only_inside_sheet_forms() {
        let found = sheet_references("root.kicad_sch", ROOT).unwrap();
        assert_eq!(found, ["sub/power.kicad_sch", "esc\\aped.kicad_sch"]);
    }

    #[test]
    fn rejects_unbalanced_text() {
        assert!(sheet_references("x", "(kicad_sch (sheet").is_err());
        assert!(sheet_references("x", "(a))").is_err());
        assert!(sheet_references("x", "(a \"open)").is_err());
    }

    #[test]
    fn resolves_relative_to_the_parent_sheet() {
        assert_eq!(
            resolve_sheet("root.kicad_sch", "a.kicad_sch").unwrap(),
            "a.kicad_sch"
        );
        assert_eq!(
            resolve_sheet("sub/p.kicad_sch", "q.kicad_sch").unwrap(),
            "sub/q.kicad_sch"
        );
        assert_eq!(
            resolve_sheet("sub/p.kicad_sch", "../r.kicad_sch").unwrap(),
            "r.kicad_sch"
        );
        assert_eq!(
            resolve_sheet("sub/p.kicad_sch", ".\\deep\\s.kicad_sch").unwrap(),
            "sub/deep/s.kicad_sch"
        );
        for bad in ["../../x.kicad_sch", "/abs.kicad_sch", "C:/x.kicad_sch", ""] {
            assert!(resolve_sheet("sub/p.kicad_sch", bad).is_err(), "{bad}");
        }
        assert!(resolve_sheet("root.kicad_sch", "../x.kicad_sch").is_err());
    }
}
