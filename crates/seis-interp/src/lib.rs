pub mod detectors;
pub mod fault;
pub mod geobody;
pub mod gridding;
pub mod horizon;
pub mod horizon_ops;
pub mod hypothesis;
pub mod kernels;
pub mod mesh;
pub mod oracles;
pub mod pointset;
pub mod polygon;
pub mod structure;
pub mod well;

pub use detectors::{
    FaultExtractParams, detect_gas_dhi_anomalies, detect_horizon_closures, detect_salt_diapirs,
    extract_fault_surfaces,
};
pub use fault::{
    FaultBarrierField, FaultGridMesh, FaultHorizonCutoff, FaultStick, FaultSurface,
    build_continuous_fault_barriers, intersect_fault_with_horizon, segments_intersect_2d,
};
pub use geobody::{Geobody3D, extract_geobodies};
pub use gridding::{
    GridAlgorithm, GridScope, HorizonGridConfig, HorizonGridReport, grid_horizon,
};
pub use horizon::{
    GridInterpMode, GridInterpReport, Horizon3D, HorizonColorMode, HorizonTracker,
    InterpGridRegion, SeedPoint, TrackEvent, TrackerConfig, despike_horizon_grid,
    make_surface_biharmonic,
};
pub use horizon_ops::{
    HorizonAttrMode, HorizonAttributeMap, StratalRgbProbe, WheelerSection, build_wheeler_section,
    compute_derived_normalized_amplitude, compute_isopach, extract_horizon_attribute,
    extract_horizon_rgb_probe, extract_proportional_stratal_slice, extract_rgt_stratal_slice,
    extract_stratal_rgb_probe,
};
pub use hypothesis::{
    DiscoveryScanResult, EvidenceItem, FindingStatus, GeologicalHypothesis,
    run_autonomous_discovery_scan,
};
pub use kernels::{
    FaultAwareSurfaceSmoothKernel, HorizonDespikeKernel, register_builtin_surface_kernels,
};
pub use oracles::{
    AttributeQcStopGateReport, AttributeRedundancyPair, AttributeStabilityCheck,
    BrickedHorizonRgtResult, FrequencySweepReport, FrequencySweepStep, HorizonOracleReport,
    RgtOracleReport, SeismicFaciesType, TimeDepthTable, WellMarkerMistie, WellTieReport,
    build_horizon_rgt_to_sbrk, compute_well_tie_oracle, evaluate_attribute_qc_stop_gate,
    run_frequency_sweep_forward_model, verify_horizon_oracle, verify_rgt_oracle,
    verify_rgt_oracle_store, verify_slice_parameter_stability,
};
pub use mesh::{
    InterpLineVertex, InterpMeshVertex, InterpSceneGeometry, MeshBuildOptions,
    build_interp_geometry, build_interp_geometry_full, build_interp_geometry_highlighted,
    build_interp_geometry_studio, build_interp_geometry_with_geobodies, grid_to_scene,
};
pub use pointset::{PickPoint3D, PointSet3D, generate_synthetic_pointsets};
pub use polygon::{
    Polygon3D, PolygonMetrics, PolygonRoiStats, compute_polygon_roi_stats, triangulate_polygon_3d,
};
pub use structure::{
    GeologicalStructure, GeologicalSynthesis, GeometryRef, HighlightState, HighlightVisual,
    StructureRenderMode, StructureScanMode, StructureScanParams, StructureStatus,
    canonical_kind_label, default_color_for_structure_kind, seismic_structure_scan,
    structure_kind_accent_hex, summarize_structure_categories,
};
pub use well::{
    WellBore, WellLogCurve, WellMarker, generate_synthetic_well, generate_synthetic_wells,
    parse_las_2_0, parse_well_markers_txt,
};
