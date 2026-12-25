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
pub mod rgt_transform;
pub mod stratigraphy;
pub mod structure;
pub mod unfaulting;
pub mod well;
pub mod well_tie;

pub use detectors::{
    ActiveContourParams, ActiveContourReport, ChannelDetectInputs, ChannelDetectParams,
    DhiDetectContext, FaultExtractParams, FlattenedChannelDetection, FlattenedChannelInputs,
    OrientedFaultExtractResult, OrientedFaultInputs, detect_carbonate_mounds, detect_channels,
    detect_channels_flattened, detect_gas_chimneys, detect_gas_dhi_anomalies,
    detect_gas_dhi_anomalies_gated, detect_horizon_closures, detect_horizon_closures_with_faults,
    detect_mtc_slumps, detect_salt_diapirs, extract_fault_skins, extract_fault_surfaces,
    extract_fault_surfaces_oriented, refine_geobody_active_contour,
    trace_closed_mask_outer_polygon,
};
pub use fault::{
    DynamicFaultBarrier3D, FaultBarrierField, FaultGridMesh, FaultHorizonCutoff, FaultStick,
    FaultSurface, build_continuous_fault_barriers, chain_2d_segments, chain_3d_segments,
    intersect_fault_with_horizon, segments_intersect_2d,
};
pub use geobody::{Geobody3D, extract_geobodies};
pub use gridding::{
    GridAlgorithm, GridScope, HorizonGridConfig, HorizonGridReport, SeismicTrendInputs,
    grid_horizon, grid_horizon_seismic_guided,
};
pub use horizon::{
    GridInterpMode, GridInterpReport, Horizon3D, HorizonColorMode, HorizonDiffStats,
    HorizonTracker, InterpGridRegion, PickProvenance, SeedPoint, SurfaceKind,
    SurgicalRetrackParams, SurgicalRetrackReport, TerminationKind, TerminationSummary, TrackEvent,
    TrackerConfig, TrackingConstraints, despike_horizon_grid, make_surface_biharmonic,
    retrack_horizon_roi,
};
pub use horizon_ops::{
    ContourLabel, ContourPolyline, HillshadeConfig, HorizonAttrMode, HorizonAttributeMap,
    HorizonContourSet, StratalRgbProbe, SurfaceMapRenderOptions, WheelerSection,
    build_wheeler_section, compute_derived_normalized_amplitude, compute_horizon_hillshade,
    compute_isopach, extract_horizon_attribute, extract_horizon_azimuth_map,
    extract_horizon_contours, extract_horizon_curvature_map, extract_horizon_dip_map,
    extract_horizon_level_contours, extract_horizon_rgb_probe, extract_horizon_structure_map,
    extract_proportional_stratal_slice, extract_rgt_stratal_slice, extract_stratal_rgb_probe,
    percentile_clip_range, recommend_contour_interval, render_surface_map_crop_rgba,
    render_surface_map_rgba, smooth_contour_polyline_chaikin,
};
pub use hypothesis::{
    DiscoveryScanResult, EvidenceItem, FindingStatus, GeologicalHypothesis,
    run_autonomous_discovery_scan,
};
pub use kernels::{
    FaultAwareSurfaceSmoothKernel, HorizonCurvature2DKernel, HorizonDespikeKernel,
    SurfaceCurvMetric, register_builtin_surface_kernels,
};
pub use oracles::{
    AttributeQcStopGateReport, AttributeRedundancyPair, AttributeStabilityCheck,
    BrickedHorizonRgtResult, ChannelOracleReport, CrossFaultHorizonCorrelation,
    FaultHorizonKinematicCheck, FaultOracleReport, FrequencySweepReport, FrequencySweepStep,
    HorizonOracleReport, HorizonRoughnessMetric, RgtOracleReport, SeismicFaciesType,
    StratigraphicFrameworkOracleReport, SurgicalFixProposal, TimeDepthTable,
    UnconformityOracleReport, VisualCritiqueReport, WellMarkerMistie, WellTieReport,
    build_horizon_rgt_to_sbrk, compute_well_tie_oracle, evaluate_attribute_qc_stop_gate,
    fault_physical_planarity_ratio, fault_voxel_planarity_ratio,
    run_frequency_sweep_forward_model, run_visual_critique_audit, verify_channel_oracle,
    verify_fault_oracle,
    verify_horizon_oracle, verify_rgt_oracle, verify_rgt_oracle_store,
    verify_slice_parameter_stability, verify_stratigraphic_framework_oracle,
    verify_unconformity_oracle,
};
pub use mesh::{
    InterpLineVertex, InterpMeshCache, InterpMeshVertex, InterpSceneGeometry, MeshBuildOptions,
    PolygonStyle3D, build_interp_geometry, build_interp_geometry_full,
    build_interp_geometry_highlighted, build_interp_geometry_studio,
    build_interp_geometry_with_geobodies, build_slice_intersections_geometry, grid_to_scene,
};
pub use pointset::{PickPoint3D, PointSet3D, generate_synthetic_pointsets};
pub use polygon::{
    Polygon3D, PolygonMetrics, PolygonRoiStats, compute_polygon_roi_stats, triangulate_polygon_3d,
};
pub use rgt_transform::{
    ObjectTransformStats, RgtTransformMapper, RgtUnitsMode, TransformDirection,
    detect_rgt_is_physical, map_z_on_rgt_trace, rgt_value_to_flat_index, transform_fault_rgt,
    transform_geobody_rgt, transform_horizon_rgt, transform_pointset_rgt, transform_polygon_rgt,
    transform_structure_rgt,
};
pub use stratigraphy::{
    AutoStratigraphyConfig, AutoStratigraphyResult, ClinoformPackageReport,
    HorizonTerminationProfile, PolygonalFaultTierReport, SequenceStratigraphyReport,
    StratigraphyInputs, TerminationClassifyResult, WheelerDiagram2D,
    analyze_clinoforms_and_wheeler, auto_interpret_stratigraphy, classify_horizon_terminations,
    classify_stratal_terminations_and_paraconformities, detect_polygonal_fault_tiers,
    detect_unconformity_horizons, heal_conformable_dropouts, promote_facies_sequence_boundaries,
};
pub use unfaulting::{
    FaultSlipPair, FaultThrowField, FaultThrowSummary, UnfaultConfig, UnfaultResult,
    UnfaultingOracleReport, estimate_fault_throws_3d, refault_horizon_to_original,
    solve_unfault_shifts_rust, unfault_volume_3d, verify_unfaulting_oracle,
};
pub use structure::{
    GeologicalStory, GeologicalStructure, GeologicalSynthesis, GeometryRef, HighlightState,
    HighlightVisual, StoryBeat, StoryChapter, StructureRenderMode, StructureScanMode,
    StructureScanParams, StructureStatus, canonical_kind_label, default_color_for_structure_kind,
    seismic_structure_scan, structure_kind_accent_hex, summarize_structure_categories,
};
pub use well::{
    WellBore, WellHorizonTieReport, WellLogCurve, WellMarker, WellMarkerHorizonTie,
    generate_synthetic_well, generate_synthetic_wells, parse_las_2_0, parse_well_markers_txt,
    tie_horizons_to_wells,
};
pub use well_tie::{
    CalibratedMarkerShift, WaveletExtractionMode, WellTieStudioParams, WellTieStudioReport,
    apply_well_tie_calibration, run_well_tie_studio,
};
