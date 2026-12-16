pub mod chat;
pub mod ipc;
pub mod kernel;
pub mod mcp;
pub mod probes;
pub mod process;

pub use ipc::{
    BridgeClientError, LiveBridgeListener, LiveBridgeRequest, LiveBridgeResponse,
    LiveBridgeShutdown, default_socket_path, send_request, serve_connection,
};
pub use kernel::{
    AgentCommand, DomainViewMut, MutationFlags, ProvenanceEntry, RoiStats, WorkspaceKernel,
};
pub use mcp::{McpDispatchMode, McpServer};
pub use probes::{
    VisualProbeMeta, render_crossplot_probe_png, render_horizon_map_probe_png,
    render_section_probe_png, render_well_composite_probe_png,
};
