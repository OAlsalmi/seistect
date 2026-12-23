//! Native GPUI Markdown (powered by `gpui-component`'s GFM `TextView::markdown`),
//! colorized diff, and terminal renderers for Agent Chat.

use std::sync::OnceLock;

use gpui::{
    AnyElement, ClipboardItem, Context, InteractiveElement, IntoElement, MouseButton,
    ParentElement, Styled, Window, div, px, rems, rgb, rgba,
};
use gpui_component::highlighter::HighlightTheme;
use gpui_component::text::{TextView, TextViewStyle};
use seis_agent::chat::{ToolDiffBlock, ToolTerminalOutput};

use crate::state::SeisWorkstation;
use crate::theme::{
    ACCENT_BLUE, ACCENT_FAULT, ACCENT_HORIZON, BG_CONTROL, BG_HOVER, BORDER_SUBTLE, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY, c,
};

fn cached_markdown_style() -> TextViewStyle {
    static STYLE: OnceLock<TextViewStyle> = OnceLock::new();
    STYLE
        .get_or_init(|| TextViewStyle {
            paragraph_gap: rems(0.45),
            heading_base_font_size: px(12.0),
            highlight_theme: HighlightTheme::default_dark().clone(),
            is_dark: true,
            ..Default::default()
        })
        .clone()
}

/// Render full GFM Markdown (headings, tables, lists, blockquotes, links, selectable text,
/// and syntax-highlighted code blocks with a top-right Copy button) via `gpui-component`'s `TextView`.
pub fn render_markdown(
    text: &str,
    session_gen: u64,
    msg_idx: usize,
    window: &mut Window,
    cx: &mut Context<SeisWorkstation>,
) -> AnyElement {
    let style = cached_markdown_style();

    let view_key = (session_gen.wrapping_mul(1_000_003)) ^ (msg_idx as u64);
    let copy_seq = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

    div()
        .text_size(px(11.0))
        .text_color(c(TEXT_PRIMARY))
        .child(
            TextView::markdown(("chat-md", view_key), text.to_string(), window, cx)
                .selectable(true)
                .style(style)
                .code_block_actions(move |code_block, _window, _cx| {
                    let code_str = code_block.code().to_string();
                    let block_idx = copy_seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let btn_id = (view_key.wrapping_mul(97)) ^ (block_idx as u64);
                    div()
                        .id(("chat-md-copy", btn_id))
                        .px(px(6.))
                        .py(px(1.5))
                        .rounded(px(4.))
                        .bg(c(BG_CONTROL))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .cursor_pointer()
                        .text_size(px(8.5))
                        .text_color(c(TEXT_SECONDARY))
                        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                            cx.stop_propagation();
                            cx.write_to_clipboard(ClipboardItem::new_string(code_str.clone()));
                        })
                        .child("Copy")
                }),
        )
        .into_any_element()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiffLineKind {
    Removed,
    Added,
    Context,
}

/// Compute compact unified diff lines between `old_text` and `new_text`.
pub fn compute_diff_lines(old_text: Option<&str>, new_text: &str) -> Vec<(DiffLineKind, String)> {
    let new_lines: Vec<&str> = new_text.lines().collect();
    let Some(old_str) = old_text else {
        return new_lines
            .into_iter()
            .map(|l| (DiffLineKind::Added, l.to_string()))
            .collect();
    };
    let old_lines: Vec<&str> = old_str.lines().collect();

    // Trim matching prefix & suffix so we focus cleanly on the changed hunk.
    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }
    let mut old_end = old_lines.len();
    let mut new_end = new_lines.len();
    while old_end > prefix
        && new_end > prefix
        && old_lines[old_end - 1] == new_lines[new_end - 1]
    {
        old_end -= 1;
        new_end -= 1;
    }

    let mut out = Vec::new();
    let ctx_start = prefix.saturating_sub(2);
    for l in &old_lines[ctx_start..prefix] {
        out.push((DiffLineKind::Context, (*l).to_string()));
    }
    for l in &old_lines[prefix..old_end] {
        out.push((DiffLineKind::Removed, (*l).to_string()));
    }
    for l in &new_lines[prefix..new_end] {
        out.push((DiffLineKind::Added, (*l).to_string()));
    }
    let ctx_end = (old_end + 2).min(old_lines.len());
    for l in &old_lines[old_end..ctx_end] {
        out.push((DiffLineKind::Context, (*l).to_string()));
    }
    out
}

/// Render an ACP file diff block with colorized `-` / `+` rows.
pub fn render_diff_block(diff: &ToolDiffBlock) -> AnyElement {
    let lines = compute_diff_lines(diff.old_text.as_deref(), &diff.new_text);
    let max_display = 36usize;
    let total = lines.len();

    let mut body = div().flex().flex_col().py(px(3.));
    for (kind, text) in lines.into_iter().take(max_display) {
        let (prefix, bg_rgba, fg_hex) = match kind {
            DiffLineKind::Removed => ("-", rgba(0xf43f5e24), 0xfca5a5),
            DiffLineKind::Added => ("+", rgba(0x22c55e24), 0x86efac),
            DiffLineKind::Context => (" ", rgba(0x00000000), TEXT_MUTED),
        };
        body = body.child(
            div()
                .px(px(6.))
                .py(px(0.5))
                .bg(bg_rgba)
                .text_size(px(9.2))
                .text_color(c(fg_hex))
                .child(format!("{prefix} {text}")),
        );
    }
    if total > max_display {
        body = body.child(
            div()
                .px(px(6.))
                .py(px(2.))
                .text_size(px(8.5))
                .text_color(c(TEXT_MUTED))
                .child(format!("… {} more diff lines", total - max_display)),
        );
    }

    div()
        .rounded(px(6.))
        .overflow_hidden()
        .bg(c(0x090d14))
        .border_1()
        .border_color(c(BORDER_SUBTLE))
        .flex()
        .flex_col()
        .child(
            div()
                .px(px(7.))
                .py(px(3.))
                .bg(c(0x111723))
                .border_b_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(px(9.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(ACCENT_HORIZON))
                        .child(format!("DIFF · {}", diff.path)),
                ),
        )
        .child(body)
        .into_any_element()
}

/// Render an ACP managed terminal execution card with live/final stdout+stderr and exit badge.
pub fn render_terminal_block(term: &ToolTerminalOutput) -> AnyElement {
    let (badge_txt, badge_col) = if term.running {
        ("RUNNING".to_string(), ACCENT_BLUE)
    } else if term.exit_code == Some(0) {
        ("EXIT 0".to_string(), 0x34d399)
    } else {
        (
            format!("EXIT {}", term.exit_code.unwrap_or(-1)),
            ACCENT_FAULT,
        )
    };

    let tail_lines: Vec<&str> = term.output.lines().collect();
    let shown = if tail_lines.len() > 24 {
        format!(
            "… ({} earlier lines)\n{}",
            tail_lines.len() - 24,
            tail_lines[tail_lines.len() - 24..].join("\n")
        )
    } else {
        term.output.clone()
    };

    div()
        .rounded(px(6.))
        .overflow_hidden()
        .bg(c(0x080b11))
        .border_1()
        .border_color(c(BORDER_SUBTLE))
        .flex()
        .flex_col()
        .child(
            div()
                .px(px(7.))
                .py(px(3.))
                .bg(c(0x111723))
                .border_b_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.))
                .child(
                    div()
                        .overflow_hidden()
                        .text_size(px(9.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(0x93c5fd))
                        .child(format!("$ {}", term.command)),
                )
                .child(
                    div()
                        .px(px(4.))
                        .py(px(0.5))
                        .rounded(px(3.))
                        .bg(c(badge_col))
                        .text_size(px(8.))
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(rgb(0x0b0e14))
                        .child(badge_txt),
                ),
        )
        .child(
            div()
                .p(px(7.))
                .text_size(px(9.2))
                .text_color(c(if shown.trim().is_empty() {
                    TEXT_MUTED
                } else {
                    TEXT_SECONDARY
                }))
                .child(if shown.trim().is_empty() {
                    "(no output)".to_string()
                } else {
                    shown
                }),
        )
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_focused_unified_diff_hunk() {
        let lines = compute_diff_lines(Some("a\nb\nc\nd"), "a\nb_mod\nc\nd");
        assert!(lines.contains(&(DiffLineKind::Removed, "b".into())));
        assert!(lines.contains(&(DiffLineKind::Added, "b_mod".into())));
        assert!(lines.contains(&(DiffLineKind::Context, "a".into())));
    }
}
