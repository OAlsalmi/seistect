//! Progressive tool registry for the in-process Native Rust agent.
//!
//! Instead of dumping all ~38 SeisTect tool schemas (~10-15k tokens) into every LLM turn,
//! the registry starts with a compact `Core` set plus a `seistect_discover_tools` meta-tool
//! that activates domain categories (`attributes`, `interpretation`, `wells`, `rgt`,
//! `visualization`, `discovery`, `export`, or `external`) on demand.

use std::collections::HashSet;
use std::path::Path;

use base64::Engine;
use serde_json::{Value, json};

use crate::chat::ChatImage;
use crate::mcp::McpServer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ToolCategory {
    Core,
    Attributes,
    Interpretation,
    Wells,
    Rgt,
    Visualization,
    Discovery,
    Export,
}

impl ToolCategory {
    pub const ALL: [ToolCategory; 8] = [
        ToolCategory::Core,
        ToolCategory::Attributes,
        ToolCategory::Interpretation,
        ToolCategory::Wells,
        ToolCategory::Rgt,
        ToolCategory::Visualization,
        ToolCategory::Discovery,
        ToolCategory::Export,
    ];

    pub fn key(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Attributes => "attributes",
            Self::Interpretation => "interpretation",
            Self::Wells => "wells",
            Self::Rgt => "rgt",
            Self::Visualization => "visualization",
            Self::Discovery => "discovery",
            Self::Export => "export",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "core" => Some(Self::Core),
            "attributes" | "attrib" | "spectral" | "gsd" | "rgb" => Some(Self::Attributes),
            "interpretation" | "interp" | "horizons" | "faults" | "picks" | "polygons" | "grid" => {
                Some(Self::Interpretation)
            }
            "wells" | "logs" | "petrophysics" | "crossplot" => Some(Self::Wells),
            "rgt" | "flattening" | "wheeler" => Some(Self::Rgt),
            "visualization" | "viz" | "display" | "ui" | "slices" | "camera" => {
                Some(Self::Visualization)
            }
            "discovery" | "geobodies" | "hypotheses" | "oracles" => Some(Self::Discovery),
            "export" => Some(Self::Export),
            _ => None,
        }
    }
}

/// Classify a SeisTect MCP tool name into a progressive-disclosure category.
pub fn categorize_seistect_tool(name: &str) -> ToolCategory {
    match name {
        "seistect_list_workspace"
        | "seistect_focus_grid"
        | "seistect_capture_live_viewport"
        | "seistect_render_visual_probe"
        | "seistect_open_window"
        | "seistect_manage_memory"
        | "seistect_manage_structures"
        | "seistect_manage_story"
        | "seistect_verify_framework"
        | "seistect_highlight_structures"
        | "seistect_query_seismic"
        | "seistect_undo_turn"
        | "seistect_list_operators"
        | "seistect_run_operator" => ToolCategory::Core,

        "seistect_stats_roi"
        | "seistect_compute_dip_volumes"
        | "seistect_compute_sweetness"
        | "seistect_compute_attribute"
        | "seistect_configure_rgb_blend"
        | "seistect_run_spectrum_qc"
        | "seistect_run_gsd_rgb_probe"
        | "seistect_check_attribute_qc_gate" => ToolCategory::Attributes,

        "seistect_track_horizon"
        | "seistect_interpret_grid"
        | "seistect_grid_horizon"
        | "seistect_fault_horizon_cutoffs"
        | "seistect_extract_horizon_attribute"
        | "seistect_verify_horizon"
        | "seistect_manage_horizon"
        | "seistect_add_fault_stick"
        | "seistect_add_point_pick"
        | "seistect_manage_polygon"
        | "seistect_stats_polygon" => ToolCategory::Interpretation,

        "seistect_sample_along_well"
        | "seistect_verify_well_tie"
        | "seistect_run_frequency_forward_model"
        | "seistect_set_crossplot" => ToolCategory::Wells,

        "seistect_build_horizon_rgt"
        | "seistect_verify_rgt"
        | "seistect_transform_rgt_domain" => ToolCategory::Rgt,

        "seistect_get_ui_state"
        | "seistect_set_camera"
        | "seistect_select_volume"
        | "seistect_manage_tabs"
        | "seistect_set_display"
        | "seistect_set_object_visibility"
        | "seistect_manage_slices"
        | "seistect_open_arbitrary_line" => ToolCategory::Visualization,

        "seistect_extract_geobodies"
        | "seistect_seismic_structure_scan"
        | "seistect_extract_faults"
        | "seistect_detect_channels"
        | "seistect_find_closures"
        | "seistect_detect_salt_and_dhi"
        | "seistect_interpret_full_survey"
        | "seistect_run_discovery_scan"
        | "seistect_list_hypotheses"
        | "seistect_review_hypothesis"
        | "seistect_provenance_log" => ToolCategory::Discovery,

        "seistect_export_artifact"
        | "seistect_save_project"
        | "seistect_export_report" => ToolCategory::Export,

        _ => ToolCategory::Discovery,
    }
}

/// Normalized tool schema ready to send to OpenAI, Anthropic, or Gemini.
#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    /// `"seistect"` for built-in in-process tools, `"meta"` for discover, or `"mcp:<server>"`.
    pub source: String,
    /// Original tool name on an external MCP server when `source` starts with `"mcp:"`.
    pub remote_name: Option<String>,
}

/// Manages active tool schemas for a Native Rust chat session.
pub struct ProgressiveToolRegistry {
    all_seistect: Vec<ToolSpec>,
    external_mcp: Vec<ToolSpec>,
    active_categories: HashSet<ToolCategory>,
    active_external_names: HashSet<String>,
    load_all: bool,
}

impl ProgressiveToolRegistry {
    pub fn new(load_all: bool) -> Self {
        let all_seistect = McpServer::tool_definitions()
            .into_iter()
            .filter_map(|def| {
                let name = def["name"].as_str()?.to_string();
                // Embedded agent runs inside seistect-gpui already -> never expose launch_app.
                if name == "seistect_launch_app" {
                    return None;
                }
                let description = def["description"].as_str().unwrap_or("").to_string();
                let input_schema = def
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                Some(ToolSpec {
                    name,
                    description,
                    input_schema,
                    source: "seistect".to_string(),
                    remote_name: None,
                })
            })
            .collect();

        let mut active_categories = HashSet::new();
        active_categories.insert(ToolCategory::Core);
        if load_all {
            for c in ToolCategory::ALL {
                active_categories.insert(c);
            }
        }

        Self {
            all_seistect,
            external_mcp: Vec::new(),
            active_categories,
            active_external_names: HashSet::new(),
            load_all,
        }
    }

    /// Replace the discovered external MCP tool specs.
    pub fn set_external_tools(&mut self, tools: Vec<ToolSpec>) {
        self.external_mcp = tools;
        if self.load_all {
            self.active_external_names = self.external_mcp.iter().map(|t| t.name.clone()).collect();
        }
    }

    pub fn discover_tool_spec() -> ToolSpec {
        ToolSpec {
            name: "seistect_discover_tools".to_string(),
            description: "Activate additional SeisTect or external MCP tool schemas on demand. Categories: attributes, interpretation, wells, rgt, visualization, discovery, export, external, all. You can also pass a keyword `query` to search tool names & descriptions.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["attributes", "interpretation", "wells", "rgt", "visualization", "discovery", "export", "external", "all"]
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional search keyword to match tool names/descriptions"
                    }
                }
            }),
            source: "meta".to_string(),
            remote_name: None,
        }
    }

    pub fn update_plan_tool_spec() -> ToolSpec {
        ToolSpec {
            name: "seistect_update_plan".to_string(),
            description: "Publish or update your live multi-step geological interpretation plan shown in the user's Agent Co-Pilot UI. Call this after initial reconnaissance and update step statuses (`pending`, `in_progress`, `completed`) as you inspect data, select attributes, interpret structures, and visually verify results.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "Ordered list of interpretation workflow steps",
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": { "type": "string", "description": "Short clear geological step description" },
                                "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] },
                                "priority": { "type": "string", "enum": ["high", "medium", "low"] }
                            },
                            "required": ["content", "status"]
                        }
                    }
                },
                "required": ["steps"]
            }),
            source: "meta".to_string(),
            remote_name: None,
        }
    }

    /// Return the currently active tool definitions to include in the next LLM API call.
    pub fn active_tools(&self) -> Vec<ToolSpec> {
        let mut out = Vec::new();
        out.push(Self::update_plan_tool_spec());
        if !self.load_all {
            out.push(Self::discover_tool_spec());
        }
        for t in &self.all_seistect {
            if self.load_all || self.active_categories.contains(&categorize_seistect_tool(&t.name))
            {
                out.push(t.clone());
            }
        }
        for t in &self.external_mcp {
            if self.load_all || self.active_external_names.contains(&t.name) {
                out.push(t.clone());
            }
        }
        out
    }

    /// Execute the `seistect_discover_tools` meta-tool, activating matching categories/tools and
    /// returning a compact summary of newly available tools.
    pub fn execute_discover(&mut self, args: &Value) -> Value {
        let mut activated: Vec<String> = Vec::new();

        if let Some(cat_str) = args.get("category").and_then(|v| v.as_str()) {
            match cat_str.trim().to_ascii_lowercase().as_str() {
                "all" => {
                    for c in ToolCategory::ALL {
                        self.active_categories.insert(c);
                    }
                    for t in &self.external_mcp {
                        self.active_external_names.insert(t.name.clone());
                    }
                    activated.extend(self.all_seistect.iter().map(|t| t.name.clone()));
                    activated.extend(self.external_mcp.iter().map(|t| t.name.clone()));
                }
                "external" => {
                    for t in &self.external_mcp {
                        self.active_external_names.insert(t.name.clone());
                        activated.push(t.name.clone());
                    }
                }
                other => {
                    if let Some(cat) = ToolCategory::from_key(other) {
                        self.active_categories.insert(cat);
                        for t in &self.all_seistect {
                            if categorize_seistect_tool(&t.name) == cat {
                                activated.push(t.name.clone());
                            }
                        }
                    }
                }
            }
        }

        if let Some(q) = args.get("query").and_then(|v| v.as_str()) {
            let ql = q.trim().to_ascii_lowercase();
            if !ql.is_empty() {
                for t in &self.all_seistect {
                    if t.name.to_ascii_lowercase().contains(&ql)
                        || t.description.to_ascii_lowercase().contains(&ql)
                    {
                        self.active_categories
                            .insert(categorize_seistect_tool(&t.name));
                        if !activated.contains(&t.name) {
                            activated.push(t.name.clone());
                        }
                    }
                }
                for t in &self.external_mcp {
                    if t.name.to_ascii_lowercase().contains(&ql)
                        || t.description.to_ascii_lowercase().contains(&ql)
                    {
                        self.active_external_names.insert(t.name.clone());
                        if !activated.contains(&t.name) {
                            activated.push(t.name.clone());
                        }
                    }
                }
            }
        }

        let external_summary: Vec<String> = self
            .external_mcp
            .iter()
            .map(|t| format!("{} ({})", t.name, t.source))
            .collect();

        json!({
            "activated_tools": activated,
            "active_tool_count": self.active_tools().len(),
            "available_categories": ToolCategory::ALL.iter().map(|c| c.key()).collect::<Vec<_>>(),
            "external_mcp_tools": external_summary,
            "note": "Activated tools are now available to call directly on your next turn."
        })
    }

    /// Look up an external MCP tool spec by its registered name.
    pub fn find_external(&self, name: &str) -> Option<&ToolSpec> {
        self.external_mcp.iter().find(|t| t.name == name)
    }

    /// Look up whether a tool name is a built-in SeisTect tool (even if its category wasn't
    /// explicitly discovered yet, we still allow executing it cleanly).
    pub fn is_seistect_tool(&self, name: &str) -> bool {
        self.all_seistect.iter().any(|t| t.name == name)
    }
}

/// If a SeisTect visual probe / viewport capture returned an `output_path` pointing to an existing
/// PNG on disk, load and base64-encode it so both vision LLMs and the GPUI chat panel can display it.
pub fn extract_image_from_tool_output(tool_name: &str, output: &Value) -> Option<ChatImage> {
    let lc = tool_name.to_ascii_lowercase();
    if !lc.contains("capture_live_viewport") && !lc.contains("render_visual_probe") {
        return None;
    }
    let path_str = output
        .get("output_path")
        .or_else(|| output.get("path"))
        .or_else(|| output.get("fallback_probe").and_then(|fp| fp.get("path")))
        .and_then(|v| v.as_str())?;
    let path = Path::new(path_str);
    let bytes = std::fs::read(path).ok()?;
    // Verify PNG magic header
    if bytes.len() < 8 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Some(ChatImage {
        mime_type: "image/png".to_string(),
        data_base64: b64,
        label: Some(
            path.file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| tool_name.to_string()),
        ),
        file_path: Some(path_str.to_string()),
    })
}

/// Build a concise human-readable one-line summary for a tool result card.
pub fn summarize_tool_result(tool_name: &str, ok: bool, output: &Value) -> String {
    if !ok {
        let msg = output
            .as_str()
            .or_else(|| output.get("error").and_then(|v| v.as_str()))
            .unwrap_or("Tool failed");
        return truncate_chars(msg, 120);
    }
    if let Some(s) = output.get("summary").and_then(|v| v.as_str()) {
        return truncate_chars(s, 120);
    }
    if let Some(p) = output.get("output_path").and_then(|v| v.as_str()) {
        return format!("Rendered {p}");
    }
    if let Some(count) = output.get("active_tool_count").and_then(|v| v.as_u64()) {
        return format!("Active tools: {count}");
    }
    let raw = serde_json::to_string(output).unwrap_or_else(|_| "ok".into());
    if raw.len() <= 110 {
        raw
    } else {
        format!("{tool_name}: {}", truncate_chars(&raw, 96))
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progressive_registry_starts_compact_and_discovers_categories() {
        let mut reg = ProgressiveToolRegistry::new(false);
        let initial = reg.active_tools();
        assert!(initial.len() <= 16, "expected compact core set, got {}", initial.len());
        assert!(initial.iter().any(|t| t.name == "seistect_discover_tools"));
        assert!(initial.iter().any(|t| t.name == "seistect_update_plan"));
        assert!(!initial.iter().any(|t| t.name == "seistect_launch_app"));
        assert!(!initial.iter().any(|t| t.name == "seistect_compute_attribute"));

        let res = reg.execute_discover(&json!({ "category": "attributes" }));
        assert!(
            res["activated_tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v.as_str() == Some("seistect_compute_attribute"))
        );
        assert!(
            reg.active_tools()
                .iter()
                .any(|t| t.name == "seistect_compute_attribute")
        );
    }
}
