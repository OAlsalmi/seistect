use std::fs;
use std::path::{Path, PathBuf};

use base64::Engine;
use seis_core::SurvInfo;
use seis_interp::{
    FaultSurface, Geobody3D, GeologicalStructure, GeologicalSynthesis, Horizon3D, Polygon3D,
    WellBore, canonical_kind_label,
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

    if !input.images.is_empty() {
        md.push_str("## 2. Visual Interpretation Captures\n\n");
        for img in &input.images {
            md.push_str(&format!(
                "### {}\n![{}](assets/{})\n_{}_\n\n",
                img.title, img.title, img.filename, img.caption
            ));
        }
    }

    md.push_str("## 3. Interpreted Geological Structures\n\n");
    if input.structures.is_empty() {
        md.push_str("_No registered structures._\n\n");
    } else {
        md.push_str("| ID | Structure | Kind | Status | Confidence | Focus (IL, XL, Z) | Summary & Conclusion |\n");
        md.push_str("|---:|---|---|---|---:|---|---|\n");
        for st in input.structures {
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
            md.push_str(&format!(
                "| #{} | **{}** | {} | {} | {:.0}% | {} | {} |\n",
                st.id,
                st.name.replace('|', "/"),
                canonical_kind_label(&st.kind),
                st.status.label(),
                st.confidence * 100.0,
                focus_str,
                note
            ));
        }
        md.push('\n');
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
            .map(|h| format!("{} ({} traces)", h.name, h.pick_count()))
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
    // 2. Self-Contained HTML Report (embedded base64 PNGs + crisp print layout)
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
        .meta{color:#94a3b8;font-size:13px;margin-bottom:20px;}\
        .card{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:16px 18px;margin-bottom:14px;}\
        .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px;}\
        figure{margin:0;background:#0f172a;border:1px solid #1e293b;border-radius:10px;overflow:hidden;}\
        figure img{display:block;width:100%;height:auto;}\
        figcaption{padding:10px 12px;font-size:12px;color:#cbd5e1;}\
        table{width:100%;border-collapse:collapse;font-size:13px;background:#111827;border-radius:8px;overflow:hidden;}\
        th,td{padding:9px 11px;text-align:left;border-bottom:1px solid #1f2937;vertical-align:top;}\
        th{background:#162033;color:#93c5fd;font-weight:600;}\
        .pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;}\
        @media print{body{background:#fff;color:#0f172a;} .card,table,figure{background:#fff;border-color:#cbd5e1;} th{background:#f1f5f9;color:#0f172a;} h1,h2{color:#0f172a;}}\
        </style></head><body><div class=\"wrap\">\n",
    );
    html.push_str(&format!("<h1>{}</h1>\n", esc(&title)));
    html.push_str(&format!(
        "<div class=\"meta\">Project: <strong>{}</strong> · Survey: <strong>{}</strong> ({}×{}×{}) · Z: {:.0}–{:.0} {} · {} structures</div>\n",
        esc(input.project_name),
        esc(&s.name),
        s.n_il(),
        s.n_xl(),
        s.n_z(),
        s.z.start,
        s.z.value_at(s.n_z().saturating_sub(1)),
        esc(unit),
        input.structures.len()
    ));

    // Executive synthesis card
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
    if !input.synthesis.recommended_next_steps.is_empty() {
        html.push_str("<p><strong>Recommended Next Steps:</strong></p><ul>");
        for step in &input.synthesis.recommended_next_steps {
            html.push_str(&format!("<li>{}</li>", esc(step)));
        }
        html.push_str("</ul>");
    }
    html.push_str("</div>\n");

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

    // Structures table
    html.push_str("<h2>3. Interpreted Geological Structures</h2>");
    if input.structures.is_empty() {
        html.push_str("<div class=\"card\"><em>No structures registered yet.</em></div>");
    } else {
        html.push_str("<table><thead><tr><th>Structure</th><th>Kind</th><th>Status</th><th>Conf.</th><th>Focus</th><th>Seismic Evidence &amp; Conclusion</th></tr></thead><tbody>");
        for st in input.structures {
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
                "<tr><td><strong>{}</strong></td><td><span class=\"pill\" style=\"background:{hex}33;color:{hex};border:1px solid {hex}\">{}</span></td><td>{}</td><td>{:.0}%</td><td>{}</td><td>{detail}</td></tr>",
                esc(&st.name),
                esc(&canonical_kind_label(&st.kind)),
                esc(st.status.label()),
                st.confidence * 100.0,
                esc(&focus_str)
            ));
        }
        html.push_str("</tbody></table>\n");
    }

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
