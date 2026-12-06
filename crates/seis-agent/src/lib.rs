pub mod kernel;
pub mod mcp;
pub mod probes;

pub use kernel::{AgentCommand, ProvenanceEntry, RoiStats, WorkspaceKernel};
pub use mcp::McpServer;
pub use probes::{
    VisualProbeMeta, render_crossplot_probe_png, render_horizon_map_probe_png,
    render_section_probe_png, render_well_composite_probe_png,
};
