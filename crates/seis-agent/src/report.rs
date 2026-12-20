use std::fs;
use std::path::{Path, PathBuf};

use base64::Engine;
use seis_core::SurvInfo;
use seis_interp::{
    FaultSurface, Geobody3D, GeologicalStructure, GeologicalSynthesis, Horizon3D, Polygon3D,
    StructureStatus, WellBore, canonical_kind_label,
};
use seis_io::VolumeMeta;

/// Optional embedded screenshot captured from the live 3D/2D workstation (or headless probe).
#[derive(Debug, Clone)]
pub struct ReportImage {
    pub title: String,
    pub caption: String,
    pub filename: String,
    pub png_bytes: Vec<u8>,
}

/// Complete workspace inputs needed to generate a Markdown + standalone HTML geological report.
pub struct GeologicalReportInput<'a> {
    pub title: String,
    pub project_name: &'a str,
    pub survey: &'a SurvInfo,
    pub volumes: &'a [VolumeMeta],
    pub horizons: &'a [Horizon3D],
    pub faults: &'a [FaultSurface],
    pub geobodies: &'a [Geobody3D],
    pub polygons: &'a [Polygon3D],
    pub wells: &'a [WellBore],
    pub structures: &'a [GeologicalStructure],
    pub synthesis: &'a GeologicalSynthesis,
    pub images: Vec<ReportImage>,
}

/// Output artifact paths produced by [`generate_geological_report`].
#[derive(Debug, Clone)]
pub struct GeologicalReportOutput {
    pub output_dir: PathBuf,
    pub markdown_path: PathBuf,
    pub html_path: PathBuf,
    pub image_paths: Vec<PathBuf>,
}

/// Write a polished Markdown report (`seistect_geological_report.md`), a self-contained HTML
/// report (`seistect_geological_report.html` with embedded base64 screenshots, dark/print styles),
/// and companion PNG files under `assets/`.
pub fn generate_geological_report(
    out_dir: &Path,
    input: &GeologicalReportInput<'_>,
) -> Result<GeologicalReportOutput, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed creating report directory '{}': {e}", out_dir.display()))?;
    let assets_dir = out_dir.join("assets");
    if !input.images.is_empty() {
        fs::create_dir_all(&assets_dir)
            .map_err(|e| format!("Failed creating report assets dir: {e}"))?;
    }

    let mut image_paths = Vec::new();
    for img in &input.images {
        let p = assets_dir.join(&img.filename);
        fs::write(&p, &img.png_bytes)
            .map_err(|e| format!("Failed writing report image '{}': {e}", p.display()))?;
        image_paths.push(p);
    }

    let s = input.survey;
    let unit = s.z_domain.unit_label();
    let title = if input.title.trim().is_empty() {
        format!("SeisTect Geological Interpretation Report — {}", input.project_name)
    } else {
        input.title.clone()
    };

    // -------------------------------------------------------------------------
    // 1. Markdown Report
    // -------------------------------------------------------------------------
    let mut md = String::new();
    md.push_str(&format!("# {title}\n\n"));
    md.push_str(&format!(
        "**Project:** `{}` · **Survey:** `{}` (`{} × {} × {}` IL/XL/Z) · **Z Range:** `{:.0}–{:.0} {unit}`\n\n",
        input.project_name,
        s.name,
        s.n_il(),
        s.n_xl(),
        s.n_z(),
        s.z.start,
        s.z.value_at(s.n_z().saturating_sub(1))
    ));

    md.push_str("## 1. Executive Geological Synthesis\n\n");
    if input.synthesis.summary.trim().is_empty() {
        md.push_str("_No geological synthesis summary recorded yet._\n\n");
    } else {
        md.push_str(&format!("{}\n\n", input.synthesis.summary.trim()));
    }
    if !input.synthesis.structural_style.trim().is_empty() {
        md.push_str(&format!(
            "- **Structural Style:** {}\n",
            input.synthesis.structural_style.trim()
        ));
    }
    if !input.synthesis.fluid_and_dhi_notes.trim().is_empty() {
        md.push_str(&format!(
            "- **Fluid & DHI Notes:** {}\n",
            input.synthesis.fluid_and_dhi_notes.trim()
        ));
    }
    if !input.synthesis.updated_by.trim().is_empty() {
        md.push_str(&format!("- **Author / Engine:** {}\n", input.synthesis.updated_by.trim()));
    }
    if !input.synthesis.uncertainties.is_empty() {
        md.push_str("\n### Key Uncertainties\n");
        for u in &input.synthesis.uncertainties {
            md.push_str(&format!("- {u}\n"));
        }
    }
    if !input.synthesis.recommended_next_steps.is_empty() {
        md.push_str("\n### Recommended Next Steps\n");
        for step in &input.synthesis.recommended_next_steps {
            md.push_str(&format!("- {step}\n"));
        }
    }
    md.push('\n');

    // Structured multi-chapter Geological Story (if authored)
    if let Some(ref story) = input.synthesis.story {
        md.push_str("## 1B. Geological Story\n\n");
        if let Some(score) = story.framework_oracle_score {
            let status_txt = match story.framework_oracle_passed {
                Some(true) => "PASSED",
                Some(false) => "NEEDS REVIEW",
                None => "UNSCORED",
            };
            md.push_str(&format!(
                "**Framework Oracle:** `{:.0}%` (`{status_txt}`) · **Story Beats:** `{} verified / {} total`\n\n",
                score * 100.0,
                story.verified_beats(),
                story.total_beats()
            ));
        }
        if !story.data_quality_caveats.is_empty() {
            md.push_str("### Data Quality & Domain Caveats\n");
            for c in &story.data_quality_caveats {
                md.push_str(&format!("- {c}\n"));
            }
            md.push('\n');
        }
        for ch in &story.chapters {
            md.push_str(&format!("### {}\n\n", ch.heading));
            if !ch.narrative.trim().is_empty() {
                md.push_str(&format!("{}\n\n", ch.narrative.trim()));
            }
            for beat in &ch.beats {
                let badge = if beat.oracle_verified { "VERIFIED" } else { "PROPOSED" };
                let fg = beat.focus_grid;
                md.push_str(&format!(
                    "- **{}** [`{badge}` · `{:.0}%` · IL {}, XL {}, {:.0} {unit}]: {}\n",
                    beat.title,
                    beat.confidence * 100.0,
                    s.inline.value_at(fg[0].min(s.n_il().saturating_sub(1))),
                    s.crossline.value_at(fg[1].min(s.n_xl().saturating_sub(1))),
                    s.z.value_at(fg[2].min(s.n_z().saturating_sub(1))),
                    beat.claim
                ));
                for ev in &beat.evidence {
                    let p_txt = match ev.passed {
                        Some(true) => " [PASS]",
                        Some(false) => " [FAIL]",
                        None => "",
                    };
                    md.push_str(&format!("  - *Evidence ({}{p_txt}):* {}\n", ev.kind, ev.summary));
                }
                for alt in &beat.alternative_hypotheses {
                    md.push_str(&format!("  - *Alternative / Falsification:* {alt}\n"));
                }
            }
            if !ch.beats.is_empty() {
                md.push('\n');
            }
        }
    }

    if !input.images.is_empty() {
        md.push_str("## 2. Visual Interpretation Captures\n\n");
        for img in &input.images {
            md.push_str(&format!(
                "### {}\n![{}](assets/{})\n_{}_\n\n",
                img.title, img.title, img.filename, img.caption
            ));
        }
    }

    let confirmed_structs: Vec<&GeologicalStructure> = input
        .structures
        .iter()
        .filter(|st| st.status == StructureStatus::Confirmed)
        .collect();
    let proposed_structs: Vec<&GeologicalStructure> = input
        .structures
        .iter()
        .filter(|st| st.status == StructureStatus::Proposed)
        .collect();
    let archived_structs: Vec<&GeologicalStructure> = input
        .structures
        .iter()
        .filter(|st| st.status == StructureStatus::Archived)
        .collect();

    md.push_str("## 3. Interpreted Geological Structures\n\n");
    let write_struct_table_md = |md: &mut String, heading: &str, list: &[&GeologicalStructure]| {
        if list.is_empty() {
            return;
        }
        md.push_str(&format!("### {heading} ({})\n\n", list.len()));
        md.push_str("| ID | Structure | Kind | Confidence | Focus (IL, XL, Z) | Evidence, Summary & Conclusion |\n");
        md.push_str("|---:|---|---|---:|---|---|\n");
        for st in list {
            let fg = st.focus_grid;
            let focus_str = format!(
                "IL {}, XL {}, {:.0} {unit}",
                s.inline.value_at(fg[0].min(s.n_il().saturating_sub(1))),
                s.crossline.value_at(fg[1].min(s.n_xl().saturating_sub(1))),
                s.z.value_at(fg[2].min(s.n_z().saturating_sub(1)))
            );
            let mut note = st.summary.replace('|', "/");
            if !st.conclusion.trim().is_empty() {
                if !note.is_empty() {
                    note.push_str(" — **Conclusion:** ");
                }
                note.push_str(&st.conclusion.replace('|', "/"));
            }
            if !st.evidence.is_empty() {
                let ev_str = st
                    .evidence
                    .iter()
                    .map(|e| {
                        let p_tag = match e.passed {
                            Some(true) => " ✓",
                            Some(false) => " ✕",
                            None => "",
                        };
                        format!("{}{p_tag}: {}", e.kind, e.summary.replace('|', "/"))
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                note.push_str(&format!(" *(Evidence: {ev_str})*"));
            }
            md.push_str(&format!(
                "| #{} | **{}** | {} | {:.0}% | {} | {} |\n",
                st.id,
                st.name.replace('|', "/"),
                canonical_kind_label(&st.kind),
                st.confidence * 100.0,
                focus_str,
                note
            ));
        }
        md.push('\n');
    };
    if confirmed_structs.is_empty() && proposed_structs.is_empty() {
        md.push_str("_No active interpreted structures._\n\n");
    } else {
        write_struct_table_md(&mut md, "Confirmed Structures", &confirmed_structs);
        write_struct_table_md(&mut md, "Proposed Candidates (Pending Review)", &proposed_structs);
    }
    if !archived_structs.is_empty() {
        md.push_str(&format!(
            "_({} archived/rejected structure candidate(s) omitted from active interpretation.)_\n\n",
            archived_structs.len()
        ));
    }

    md.push_str("## 4. Subsurface Inventory\n\n");
    md.push_str(&format!(
        "- **Volumes ({}):** {}\n",
        input.volumes.len(),
        input
            .volumes
            .iter()
            .map(|v| format!("{} ({})", v.name, v.role.short_badge()))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    md.push_str(&format!(
        "- **Horizons ({}):** {}\n",
        input.horizons.len(),
        input
            .horizons
            .iter()
            .map(|h| {
                let ts = h.termination_summary();
                format!(
                    "{} [{} · {} traces · cutoffs={} trunc/onlap={} pinch={}]",
                    h.name,
                    h.surface_kind.label(),
                    h.pick_count(),
                    ts.fault_cutoff_cells,
                    ts.unconformity_truncation_cells + ts.onlap_downlap_cells,
                    ts.stratigraphic_pinchout_cells
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    ));
    md.push_str(&format!(
        "- **Faults ({}):** {}\n",
        input.faults.len(),
        input
            .faults
            .iter()
            .map(|f| format!("{} ({} sticks)", f.name, f.sticks.len()))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    md.push_str(&format!(
        "- **3D Geobodies ({}):** {}\n",
        input.geobodies.len(),
        input
            .geobodies
            .iter()
            .map(|g| format!("{} ({} vox, {:.2}M m³)", g.name, g.voxel_count(), g.gross_rock_volume_m3 / 1e6))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    md.push_str(&format!(
        "- **Polygons / Closures ({}):** {}\n",
        input.polygons.len(),
        input
            .polygons
            .iter()
            .map(|p| format!("{} [{}]", p.name, p.category))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    md.push_str(&format!(
        "- **Wells ({}):** {}\n",
        input.wells.len(),
        input
            .wells
            .iter()
            .map(|w| w.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    ));

    let markdown_path = out_dir.join("seistect_geological_report.md");
    fs::write(&markdown_path, &md)
        .map_err(|e| format!("Failed writing markdown report: {e}"))?;

    // -------------------------------------------------------------------------
    // 2. Self-Contained HTML Report (100% parity with Markdown + base64 PNGs)
    // -------------------------------------------------------------------------
    let esc = |t: &str| -> String {
        t.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
    };

    let mut html = String::new();
    html.push_str("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">\n");
    html.push_str(&format!("<title>{}</title>\n", esc(&title)));
    html.push_str(
        "<style>\
        body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b101a;color:#e5edf7;margin:0;padding:28px 36px;line-height:1.55;}\
        .wrap{max-width:1160px;margin:0 auto;}\
        h1{font-size:26px;margin:0 0 6px;color:#f8fafc;}\
        h2{font-size:17px;margin:28px 0 12px;padding-bottom:6px;border-bottom:1px solid #1e293b;color:#7dd3fc;}\
        h3{font-size:14px;margin:16px 0 8px;color:#cbd5e1;}\
        .meta{color:#94a3b8;font-size:13px;margin-bottom:20px;}\
        .card{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:16px 18px;margin-bottom:14px;}\
        .beat{border-left:3px solid #38bdf8;padding:8px 12px;margin:10px 0;background:#0f172a;border-radius:0 8px 8px 0;}\
        .beat.ok{border-left-color:#34d399;}\
        .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px;}\
        figure{margin:0;background:#0f172a;border:1px solid #1e293b;border-radius:10px;overflow:hidden;}\
        figure img{display:block;width:100%;height:auto;}\
        figcaption{padding:10px 12px;font-size:12px;color:#cbd5e1;}\
        table{width:100%;border-collapse:collapse;font-size:13px;background:#111827;border-radius:8px;overflow:hidden;margin-bottom:14px;}\
        th,td{padding:9px 11px;text-align:left;border-bottom:1px solid #1f2937;vertical-align:top;}\
        th{background:#162033;color:#93c5fd;font-weight:600;}\
        .pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;}\
        .badge-ok{background:#064e3b;color:#6ee7b7;border:1px solid #10b981;}\
        .badge-prop{background:#451a03;color:#fcd34d;border:1px solid #f59e0b;}\
        @media print{body{background:#fff;color:#0f172a;} .card,table,figure,.beat{background:#fff;border-color:#cbd5e1;} th{background:#f1f5f9;color:#0f172a;} h1,h2,h3{color:#0f172a;}}\
        </style></head><body><div class=\"wrap\">\n",
    );
    html.push_str(&format!("<h1>{}</h1>\n", esc(&title)));
    html.push_str(&format!(
        "<div class=\"meta\">Project: <strong>{}</strong> · Survey: <strong>{}</strong> ({}×{}×{}) · Z: {:.0}–{:.0} {} · {} confirmed / {} proposed structures</div>\n",
        esc(input.project_name),
        esc(&s.name),
        s.n_il(),
        s.n_xl(),
        s.n_z(),
        s.z.start,
        s.z.value_at(s.n_z().saturating_sub(1)),
        esc(unit),
        confirmed_structs.len(),
        proposed_structs.len()
    ));

    // Executive synthesis card (including uncertainties & next steps!)
    html.push_str("<h2>1. Executive Geological Synthesis</h2><div class=\"card\">");
    if input.synthesis.summary.trim().is_empty() {
        html.push_str("<p><em>No geological synthesis recorded yet.</em></p>");
    } else {
        html.push_str(&format!("<p>{}</p>", esc(input.synthesis.summary.trim())));
    }
    if !input.synthesis.structural_style.trim().is_empty() {
        html.push_str(&format!(
            "<p><strong>Structural Style:</strong> {}</p>",
            esc(input.synthesis.structural_style.trim())
        ));
    }
    if !input.synthesis.fluid_and_dhi_notes.trim().is_empty() {
        html.push_str(&format!(
            "<p><strong>Fluid &amp; DHI Notes:</strong> {}</p>",
            esc(input.synthesis.fluid_and_dhi_notes.trim())
        ));
    }
    if !input.synthesis.uncertainties.is_empty() {
        html.push_str("<p><strong>Key Uncertainties:</strong></p><ul>");
        for u in &input.synthesis.uncertainties {
            html.push_str(&format!("<li>{}</li>", esc(u)));
        }
        html.push_str("</ul>");
    }
    if !input.synthesis.recommended_next_steps.is_empty() {
        html.push_str("<p><strong>Recommended Next Steps:</strong></p><ul>");
        for step in &input.synthesis.recommended_next_steps {
            html.push_str(&format!("<li>{}</li>", esc(step)));
        }
        html.push_str("</ul>");
    }
    html.push_str("</div>\n");

    // Structured Geological Story in HTML
    if let Some(ref story) = input.synthesis.story {
        html.push_str("<h2>1B. Geological Story</h2>");
        for ch in &story.chapters {
            html.push_str("<div class=\"card\">");
            html.push_str(&format!("<h3>{}</h3>", esc(&ch.heading)));
            if !ch.narrative.trim().is_empty() {
                html.push_str(&format!("<p>{}</p>", esc(ch.narrative.trim())));
            }
            for beat in &ch.beats {
                let cls = if beat.oracle_verified { "beat ok" } else { "beat" };
                let pill_cls = if beat.oracle_verified {
                    "pill badge-ok"
                } else {
                    "pill badge-prop"
                };
                let badge_lbl = if beat.oracle_verified { "ORACLE VERIFIED" } else { "PROPOSED" };
                let fg = beat.focus_grid;
                html.push_str(&format!(
                    "<div class=\"{cls}\"><strong>{}</strong> <span class=\"{pill_cls}\">{badge_lbl} · {:.0}%</span> <small style=\"color:#94a3b8\">IL {}, XL {}, {:.0} {}</small><p style=\"margin:4px 0\">{}</p>",
                    esc(&beat.title),
                    beat.confidence * 100.0,
                    s.inline.value_at(fg[0].min(s.n_il().saturating_sub(1))),
                    s.crossline.value_at(fg[1].min(s.n_xl().saturating_sub(1))),
                    s.z.value_at(fg[2].min(s.n_z().saturating_sub(1))),
                    esc(unit),
                    esc(&beat.claim)
                ));
                if !beat.evidence.is_empty() {
                    html.push_str("<small style=\"color:#93c5fd\">");
                    html.push_str(
                        &beat
                            .evidence
                            .iter()
                            .map(|e| format!("{}: {}", esc(&e.kind), esc(&e.summary)))
                            .collect::<Vec<_>>()
                            .join(" · "),
                    );
                    html.push_str("</small>");
                }
                if !beat.alternative_hypotheses.is_empty() {
                    html.push_str("<br><small style=\"color:#fbbf24\">Alternative / Caveat: ");
                    html.push_str(
                        &beat
                            .alternative_hypotheses
                            .iter()
                            .map(|a| esc(a))
                            .collect::<Vec<_>>()
                            .join(" | "),
                    );
                    html.push_str("</small>");
                }
                html.push_str("</div>");
            }
            html.push_str("</div>\n");
        }
    }

    // Embedded visual captures
    if !input.images.is_empty() {
        html.push_str("<h2>2. Visual Interpretation Captures</h2><div class=\"grid\">");
        for img in &input.images {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&img.png_bytes);
            html.push_str(&format!(
                "<figure><img src=\"data:image/png;base64,{b64}\" alt=\"{}\"><figcaption><strong>{}</strong> — {}</figcaption></figure>",
                esc(&img.title),
                esc(&img.title),
                esc(&img.caption)
            ));
        }
        html.push_str("</div>\n");
    }

    // Structures tables (Confirmed separated from Proposed!)
    html.push_str("<h2>3. Interpreted Geological Structures</h2>");
    let write_struct_table_html = |html: &mut String, heading: &str, list: &[&GeologicalStructure]| {
        if list.is_empty() {
            return;
        }
        html.push_str(&format!("<h3>{} ({})</h3>", esc(heading), list.len()));
        html.push_str("<table><thead><tr><th>Structure</th><th>Kind</th><th>Conf.</th><th>Focus</th><th>Seismic Evidence &amp; Conclusion</th></tr></thead><tbody>");
        for st in list {
            let hex = format!("#{:06x}", st.color_hex());
            let fg = st.focus_grid;
            let focus_str = format!(
                "IL {}, XL {}, {:.0} {unit}",
                s.inline.value_at(fg[0].min(s.n_il().saturating_sub(1))),
                s.crossline.value_at(fg[1].min(s.n_xl().saturating_sub(1))),
                s.z.value_at(fg[2].min(s.n_z().saturating_sub(1)))
            );
            let mut detail = esc(&st.summary);
            if !st.conclusion.trim().is_empty() {
                detail.push_str("<br><strong>Conclusion:</strong> ");
                detail.push_str(&esc(&st.conclusion));
            }
            if !st.evidence.is_empty() {
                detail.push_str("<br><small style=\"color:#94a3b8\">");
                detail.push_str(
                    &st.evidence
                        .iter()
                        .map(|e| format!("{}: {}", esc(&e.kind), esc(&e.summary)))
                        .collect::<Vec<_>>()
                        .join(" · "),
                );
                detail.push_str("</small>");
            }
            html.push_str(&format!(
                "<tr><td><strong>{}</strong></td><td><span class=\"pill\" style=\"background:{hex}33;color:{hex};border:1px solid {hex}\">{}</span></td><td>{:.0}%</td><td>{}</td><td>{detail}</td></tr>",
                esc(&st.name),
                esc(&canonical_kind_label(&st.kind)),
                st.confidence * 100.0,
                esc(&focus_str)
            ));
        }
        html.push_str("</tbody></table>\n");
    };
    if confirmed_structs.is_empty() && proposed_structs.is_empty() {
        html.push_str("<div class=\"card\"><em>No active structures registered yet.</em></div>");
    } else {
        write_struct_table_html(&mut html, "Confirmed Structures", &confirmed_structs);
        write_struct_table_html(&mut html, "Proposed Candidates (Pending Review)", &proposed_structs);
    }

    // Section 4: Subsurface Inventory (now matches Markdown 100%!)
    html.push_str("<h2>4. Subsurface Inventory</h2><div class=\"card\"><ul>");
    html.push_str(&format!(
        "<li><strong>Volumes ({}):</strong> {}</li>",
        input.volumes.len(),
        esc(&input
            .volumes
            .iter()
            .map(|v| format!("{} ({})", v.name, v.role.short_badge()))
            .collect::<Vec<_>>()
            .join(", "))
    ));
    html.push_str(&format!(
        "<li><strong>Horizons ({}):</strong> {}</li>",
        input.horizons.len(),
        esc(&input
            .horizons
            .iter()
            .map(|h| {
                let ts = h.termination_summary();
                format!(
                    "{} [{} · {} traces · cutoffs={} trunc/onlap={} pinch={}]",
                    h.name,
                    h.surface_kind.label(),
                    h.pick_count(),
                    ts.fault_cutoff_cells,
                    ts.unconformity_truncation_cells + ts.onlap_downlap_cells,
                    ts.stratigraphic_pinchout_cells
                )
            })
            .collect::<Vec<_>>()
            .join(", "))
    ));
    html.push_str(&format!(
        "<li><strong>Faults ({}):</strong> {}</li>",
        input.faults.len(),
        esc(&input
            .faults
            .iter()
            .map(|f| format!("{} ({} sticks)", f.name, f.sticks.len()))
            .collect::<Vec<_>>()
            .join(", "))
    ));
    html.push_str(&format!(
        "<li><strong>3D Geobodies ({}):</strong> {}</li>",
        input.geobodies.len(),
        esc(&input
            .geobodies
            .iter()
            .map(|g| format!("{} ({} vox)", g.name, g.voxel_count()))
            .collect::<Vec<_>>()
            .join(", "))
    ));
    html.push_str(&format!(
        "<li><strong>Polygons / Closures ({}):</strong> {}</li>",
        input.polygons.len(),
        esc(&input
            .polygons
            .iter()
            .map(|p| format!("{} [{}]", p.name, p.category))
            .collect::<Vec<_>>()
            .join(", "))
    ));
    html.push_str(&format!(
        "<li><strong>Wells ({}):</strong> {}</li>",
        input.wells.len(),
        esc(&input
            .wells
            .iter()
            .map(|w| w.name.as_str())
            .collect::<Vec<_>>()
            .join(", "))
    ));
    html.push_str("</ul></div>\n");

    html.push_str("</div></body></html>\n");
    let html_path = out_dir.join("seistect_geological_report.html");
    fs::write(&html_path, &html).map_err(|e| format!("Failed writing HTML report: {e}"))?;

    Ok(GeologicalReportOutput {
        output_dir: out_dir.to_path_buf(),
        markdown_path,
        html_path,
        image_paths,
    })
}
