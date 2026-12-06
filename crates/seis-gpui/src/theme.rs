use gpui::{Hsla, Rgba, rgba, rgb};

// =============================================================================
// SeisTect GPUI Design System — Zed One Dark / Linear Obsidian Palette
// =============================================================================

pub const BG_APP: u32 = 0x0b0e14;
pub const BG_HEADER: u32 = 0x0f131b;
pub const BG_SIDEBAR: u32 = 0x10141d;
pub const BG_CARD: u32 = 0x151b26;
pub const BG_CONTROL: u32 = 0x1d2534;
pub const BG_HOVER: u32 = 0x263145;
pub const BG_ACTIVE_TINT: u32 = 0x1d3458;

pub const BORDER_SUBTLE: u32 = 0x222a3a;
pub const BORDER_STRONG: u32 = 0x334059;

pub const TEXT_PRIMARY: u32 = 0xeef2f8;
pub const TEXT_SECONDARY: u32 = 0x9aa6bc;
pub const TEXT_MUTED: u32 = 0x62708a;

pub const ACCENT_BLUE: u32 = 0x3b82f6;
pub const ACCENT_BLUE_HOVER: u32 = 0x60a5fa;
pub const ACCENT_INLINE: u32 = 0xf87171;
pub const ACCENT_CROSSLINE: u32 = 0x34d399;
pub const ACCENT_ZSLICE: u32 = 0x38bdf8;
pub const ACCENT_HORIZON: u32 = 0xfbbf24;
pub const ACCENT_FAULT: u32 = 0xf472b6;
pub const ACCENT_CLOUD: u32 = 0xa78bfa;
pub const ACCENT_WELL: u32 = 0xfde047;

pub fn c(hex: u32) -> Rgba {
    rgb(hex)
}

pub fn hud_bg() -> Rgba {
    rgba(0x0d1118d8)
}

pub fn hud_border() -> Rgba {
    rgba(0xffffff1a)
}

pub fn glass_chip_bg(accent: u32, active: bool) -> Hsla {
    if active {
        let mut h: Hsla = rgb(accent).into();
        h.a = 0.22;
        h
    } else {
        rgba(0x1b2230c8).into()
    }
}

pub fn glass_chip_border(accent: u32, active: bool) -> Hsla {
    if active {
        let mut h: Hsla = rgb(accent).into();
        h.a = 0.85;
        h
    } else {
        rgba(0xffffff18).into()
    }
}
