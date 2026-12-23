#![recursion_limit = "256"]

pub mod chat;
pub mod datasets;
pub mod http_mcp;
pub mod ipc;
pub mod kernel;
pub mod mcp;
pub mod probes;
pub mod process;
pub mod report;
pub mod undo;

pub use datasets::{LoadedF3Dataset, try_load_f3_dataset, try_load_f3_dataset_from};
pub use http_mcp::{HttpMcpExecutor, LoopbackHttpMcpServer};
pub use ipc::{
    BridgeClientError, LiveBridgeListener, LiveBridgeRequest, LiveBridgeResponse,
    LiveBridgeShutdown, default_socket_path, send_request, serve_connection,
};
pub use kernel::{
    AgentCommand, DomainViewMut, GeologicalMemoryEntry, MutationFlags, ProjectGeologicalMemory,
    ProvenanceEntry, RoiStats, SafetyTier, WorkspaceKernel, build_operator_request_from_json,
    catalog_entry_to_json, parse_backend_kind,
    parse_backend_policy, parse_op_category,
};
pub use mcp::{McpDispatchMode, McpServer};
pub use probes::{
    CartographicMapStyle, VisualProbeMeta, draw_amplitude_polarity_legend,
    render_arbitrary_line_probe_png, render_arbitrary_line_probe_png_with_polarity,
    render_cartographic_surface_map_png, render_crossplot_probe_png, render_horizon_map_probe_png,
    render_section_probe_annotated_png, render_section_probe_annotated_png_with_polarity,
    render_section_probe_png, render_well_composite_probe_png,
};
pub use report::{
    GeologicalReportInput, GeologicalReportOutput, ReportImage, generate_geological_report,
};
pub use undo::{DEFAULT_MAX_UNDO_STEPS, WorkspaceSnapshot, WorkspaceTransaction, WorkspaceUndoStack};
