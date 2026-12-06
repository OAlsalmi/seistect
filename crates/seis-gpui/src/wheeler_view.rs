use std::sync::Arc;

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement, RenderImage,
    Styled, StyledImage, Window, div, img, px, rgb,
};
use image::{Frame, RgbaImage};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, TrcKeyZSampling};
use seis_interp::build_wheeler_section;
use seis_io::VolumeRole;
use smallvec::SmallVec;

use crate::icons::{Icon, icon};
use crate::state::{SeisWorkstation, SidebarTab};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CROSSLINE, ACCENT_INLINE, ACCENT_WELL, ACCENT_ZSLICE, BG_CARD, BG_CONTROL,
    BG_HEADER, BG_HOVER, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::widgets::{icon_action_button, step_btn};

impl SeisWorkstation {
    /// Interactive Chronostratigraphic Wheeler Diagram Window (Geologic Time vs. Space).
    /// Maps seismic traces using the 3D Relative Geologic Time (RGT) cube into uniform
    /// chronostratigraphic bins, explicitly exposing depositional hiatuses / unconformities
    /// (dark masked gaps) and flattening dipping clinoforms into paleodepositional time.
    pub fn render_wheeler_view(
        &mut self,
        tab_idx: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let axis = self
            .viz_tabs
            .get(tab_idx)
            .map(|t| {
                if t.section_axis == SliceAxis::Crossline {
                    SliceAxis::Crossline
                } else {
                    SliceAxis::Inline
                }
            })
            .unwrap_or(SliceAxis::Inline);

        let survey = self.volume.survey().clone();
        let slice_idx = self.slice_index(axis);

        // Locate RGT volume in the Multi-Volume Registry (or fall back to FlattenerArtifacts)
        let rgt_entry = self
            .volumes
            .get_by_role(VolumeRole::RelativeGeologicTime)
            .cloned();
        let has_rgt = rgt_entry.is_some();

        let (wheeler_img, hiatus_pct, rgt_span_label) = if let Some(rgt_e) = rgt_entry {
            let raw_e = self.volumes.primary_raw().clone();
            let key = (
                axis,
                slice_idx,
                raw_e.meta.id.0,
                rgt_e.meta.id.0,
            );
            if self.wheeler_cache_key != Some(key) || self.wheeler_image.is_none() {
                if let Some(old) = self.wheeler_image.take() {
                    window.drop_image(old).ok();
                }
                let raw_brick = raw_e.store.read_brick(TrcKeyZSampling::full(&survey));
                let rgt_brick = rgt_e.store.read_brick(TrcKeyZSampling::full(&survey));
                let ws = build_wheeler_section(
                    &raw_brick,
                    &rgt_brick,
                    axis,
                    slice_idx,
                    survey.n_z(),
                );
                let p98 = raw_e.meta.stats.p98_abs.max(1e-4);
                let mapper = ColorMapper {
                    preset: ColormapPreset::SeismicRwb,
                    clip_min: -p98,
                    clip_max: p98,
                    symmetric: true,
                    reverse: false,
                    opacity: 1.0,
                };
                let mut rgba = RgbaImage::new(ws.width as u32, ws.n_geo_time as u32);
                for gt in 0..ws.n_geo_time {
                    for x in 0..ws.width {
                        let v = ws.values[gt * ws.width + x];
                        let px_rgba = if v.is_finite() {
                            mapper.map_rgba(v)
                        } else {
                            // Unconformity / Hiatus / Erosion gap indicator (deep slate hatch)
                            if (x + gt) % 6 == 0 {
                                [28, 36, 48, 255]
                            } else {
                                [14, 18, 26, 255]
                            }
                        };
                        rgba.put_pixel(x as u32, gt as u32, image::Rgba(px_rgba));
                    }
                }
                let frame = Frame::new(rgba);
                let ri = Arc::new(RenderImage::new(SmallVec::from_elem(frame, 1)));
                self.wheeler_image = Some(ri);
                self.wheeler_cache_key = Some(key);
                self.wheeler_last_hiatus = ws.hiatus_fraction * 100.0;
                self.wheeler_last_rgt_span = format!(
                    "RGT {:.0}..{:.0} {}",
                    ws.rgt_min,
                    ws.rgt_max,
                    survey.z_domain.unit_label()
                );
            }
            (
                self.wheeler_image.clone(),
                self.wheeler_last_hiatus,
                self.wheeler_last_rgt_span.clone(),
            )
        } else {
            (None, 0.0, "No RGT volume computed yet".to_string())
        };

        let axis_label = match axis {
            SliceAxis::Crossline => format!("Crossline {}", survey.crossline.value_at(slice_idx)),
            _ => format!("Inline {}", survey.inline.value_at(slice_idx)),
        };

        let header = div()
            .h(px(34.))
            .px(px(10.))
            .bg(c(BG_HEADER))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(icon(Icon::Layers, 13.0, 0x34d399))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(0x34d399))
                            .child("Wheeler Chronostrat"),
                    )
                    .child(div().w(px(1.)).h(px(14.)).bg(c(BORDER_SUBTLE)).mx(px(2.)))
                    .child(
                        div()
                            .id("wh-il")
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if axis == SliceAxis::Inline {
                                c(ACCENT_INLINE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(if axis == SliceAxis::Inline {
                                rgb(0x0b0e14)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        tab.section_axis = SliceAxis::Inline;
                                    }
                                    this.wheeler_cache_key = None;
                                    cx.notify();
                                }),
                            )
                            .child("Inline"),
                    )
                    .child(
                        div()
                            .id("wh-xl")
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if axis == SliceAxis::Crossline {
                                c(ACCENT_CROSSLINE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(if axis == SliceAxis::Crossline {
                                rgb(0x0b0e14)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        tab.section_axis = SliceAxis::Crossline;
                                    }
                                    this.wheeler_cache_key = None;
                                    cx.notify();
                                }),
                            )
                            .child("Crossline"),
                    )
                    .child(step_btn(
                        "wh-prev",
                        "−",
                        cx.listener(move |this, _, _, cx| {
                            this.nudge_slice(axis, -1);
                            this.wheeler_cache_key = None;
                            cx.notify();
                        }),
                    ))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child(axis_label),
                    )
                    .child(step_btn(
                        "wh-next",
                        "+",
                        cx.listener(move |this, _, _, cx| {
                            this.nudge_slice(axis, 1);
                            this.wheeler_cache_key = None;
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child(if has_rgt {
                                format!("{rgt_span_label} · Hiatus: {hiatus_pct:.1}%")
                            } else {
                                rgt_span_label
                            }),
                    )
                    .child(
                        div()
                            .id("wh-close")
                            .px(px(7.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(11.))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.close_viz_tab(tab_idx);
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            );

        let body: AnyElement = if let Some(ri) = wheeler_img {
            div()
                .flex_1()
                .w_full()
                .bg(c(0x0b0f17))
                .relative()
                .flex()
                .flex_col()
                .child(
                    div()
                        .flex_1()
                        .w_full()
                        .p(px(12.))
                        .flex()
                        .child(
                            img(ri)
                                .size_full()
                                .object_fit(gpui::ObjectFit::Fill),
                        ),
                )
                .child(
                    div()
                        .h(px(24.))
                        .px(px(12.))
                        .bg(c(0x0f141e))
                        .border_t_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(px(10.))
                        .text_color(c(TEXT_MUTED))
                        .child("Vertical Axis: Relative Geologic Time (Youngest ↑ → Oldest ↓) · Hatched dark zones = Hiatus / Erosion")
                        .child(format!("{} wells in survey", self.wells.len())),
                )
                .into_any_element()
        } else {
            div()
                .flex_1()
                .w_full()
                .bg(c(0x0a0d13))
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .max_w(px(460.))
                        .p(px(22.))
                        .rounded(px(12.))
                        .bg(c(BG_CARD))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(10.))
                        .child(icon(Icon::Layers, 28.0, 0x34d399))
                        .child(
                            div()
                                .text_size(px(14.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child("Chronostratigraphic Wheeler View Needs an RGT Volume"),
                        )
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(c(TEXT_SECONDARY))
                                .child("Run the 3D Seismic Flattener (Hale / Wu 2022 + Mojo) to generate a Relative Geologic Time (RGT) cube. It will register automatically into this Wheeler diagram and enable RGT Stratal Slicing in 2D Map."),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(8.))
                                .pt(px(4.))
                                .child(icon_action_button(
                                    "wh-run-flatten",
                                    Icon::Layers,
                                    0xffffff,
                                    "Run 3D Flattener Now",
                                    true,
                                    cx.listener(|this, _, window, cx| {
                                        this.sidebar_open = true;
                                        this.sidebar_tab = SidebarTab::Mojo;
                                        this.mojo_sub_tab = crate::flattener_ui::MojoSubTab::Flattener;
                                        this.run_3d_flattening(window, cx);
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "wh-open-settings",
                                    Icon::Sliders,
                                    ACCENT_ZSLICE,
                                    "Open Flattener Panel",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.sidebar_open = true;
                                        this.sidebar_tab = SidebarTab::Mojo;
                                        this.mojo_sub_tab = crate::flattener_ui::MojoSubTab::Flattener;
                                        cx.notify();
                                    }),
                                )),
                        ),
                )
                .into_any_element()
        };

        let _ = (ACCENT_BLUE, ACCENT_WELL);
        div()
            .flex_1()
            .h_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(header)
            .child(body)
            .into_any_element()
    }
}
