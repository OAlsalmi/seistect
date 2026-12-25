pub mod advanced_structural;
pub mod advanced_trace;
pub mod avo;
pub mod backend;
pub mod dip;
pub mod engine;
pub mod geobody_kernels;
pub mod geometry;
pub mod gpu_compute;
pub mod graph;
pub mod kernels;
pub mod milestone1;
pub mod milestone3;
pub mod mojo;
pub mod spec;
pub mod spectral;
pub mod streaming;
pub mod volume_op;

pub use advanced_structural::{
    AberrancyKernel, EigenCoherenceC3Kernel, FaultEnhanceKernel, FaultLikelihoodKernel,
    ReflectorConvergenceKernel, ShapeCurvatureKernel, SofKuwaharaKernel,
    register_phase2_structural_kernels,
};
pub use advanced_trace::{
    CosinePhaseKernel, PhaseRotateKernel, PseudoReliefKernel, SpectralWhiteningKernel,
    ThinBedIndicatorKernel, TraceAgcKernel, WeightedFreqBandwidthKernel,
    register_phase1_trace_kernels,
};
pub use avo::{
    AvoAnalysisSummary, AvoOutputVolume, AvoShueyParams, AvoShueyResult,
    compute_avo_shuey_streaming, generate_synthetic_avo_stacks,
};
pub use backend::{
    CBrickView, CBrickViewMut, ComputeBackend, CustomKernelInfo, CustomKernelParam, RustCpuBackend,
};
pub use dip::{
    DipConfig, DipVolumeSet, SlopeVolumeSet, compute_structure_tensor_dip,
    compute_structure_tensor_slopes_brick, dip_steered_median_filter,
};
pub use engine::{AttributeEngine, BackendBenchmark};
pub use geobody_kernels::{
    FaciesClassSummary, GasChimneyKernel, LocalChaosTextureKernel, SeismicFaciesResult,
    compute_gas_chimney_brick, compute_local_chaos_texture_brick, compute_seismic_facies_clusters,
    register_geobody_attribute_kernels,
};
pub use geometry::{
    CurvatureVolumeSet, GlcmTextureSet, compute_curvature_3d, compute_curvature_direct,
    compute_dip_guided_variance, compute_dip_guided_variance_direct, compute_glcm_slice,
    compute_sobel_3d,
};
pub use gpu_compute::WgpuComputeBackend;
pub use kernels::{
    BuiltinAttrKernel, DipSteeredMedianKernel, GlcmTexture3DKernel, GsdSpectralRgbKernel,
    GstDipSetKernel, IsaMatchingPursuitKernel, LowFreqShadowKernel,
    attribute_kind_to_operator_call, register_builtin_attribute_kernels,
    register_wgpu_attribute_kernels,
};
pub use milestone1::{
    FaultOsvKernel, FaultOsvResult, FootprintAudit, FootprintSuppressKernel, SofDiffusionKernel,
    UnconformityLikelihoodKernel, UnconformityLikelihoodSet, compute_fault_osv_brick,
    compute_footprint_suppress_brick, compute_sof_diffusion_brick,
    compute_unconformity_likelihood_brick, detect_acquisition_footprint_score,
    register_milestone1_kernels, rhr_strike_diff_deg,
};
pub use milestone3::{
    FrangiVesselnessKernel, FrangiVesselnessResult, compute_frangi_vesselness_brick,
    register_milestone3_kernels,
};
pub use graph::{
    AttributeDag, DagOp, SpectralRgbResult, compute_gsd_rgb, compute_gsd_rgb_with_backend,
    compute_spectral_rgb,
};
pub use mojo::{
    CKernelMeta, KernelVerificationReport, MojoAbiVersionFn, MojoBackend, MojoKernelCountFn,
    MojoKernelMetaFn, MojoLoadError, MojoRmsEnergyFn, MojoRunKernelFn, MojoSimilarityFn,
    MojoV2KernelCountFn, MojoV2RunMultiFn, SEIS_MOJO_ABI_VERSION, SEIS_MOJO_ABI_VERSION_V2,
};
pub use spec::{AttributeFamily, AttributeKind, AttributeSpec};
pub use spectral::{
    AmplitudeSpectrum, GsdMode, IsaAtom, IsaConfig, IsaFrequencyGather, compute_amplitude_spectrum,
    compute_gsd_brick, compute_gsd_rgb_fused_bricks, compute_gsd_rgb_fused_into, compute_isa_trace,
    compute_low_freq_shadow_brick, narrow_rgb_frequencies_for_thickness, tuning_frequency_hz,
    tuning_thickness_ms,
};
pub use streaming::{
    BrickedGstDipSet, compute_attribute_to_sbrk, compute_dip_steered_median_to_sbrk,
    compute_gst_dip_set_to_sbrk,
};
pub use volume_op::{
    ComputedVolumeOutput, ResolvedVolumeOp, VolumeOpParams, VolumeOpResult, derive_volume_prefix,
    execute_volume_op, resolve_volume_op,
};
