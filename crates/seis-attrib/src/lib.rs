pub mod backend;
pub mod dip;
pub mod engine;
pub mod graph;
pub mod mojo;
pub mod spec;
pub mod spectral;

pub use backend::{
    CBrickView, CBrickViewMut, ComputeBackend, CustomKernelInfo, CustomKernelParam, RustCpuBackend,
};
pub use dip::{DipConfig, DipVolumeSet, compute_structure_tensor_dip, dip_steered_median_filter};
pub use engine::{AttributeEngine, BackendBenchmark};
pub use graph::{AttributeDag, DagOp, SpectralRgbResult, compute_gsd_rgb, compute_spectral_rgb};
pub use mojo::{
    CKernelMeta, KernelVerificationReport, MojoAbiVersionFn, MojoBackend, MojoKernelCountFn,
    MojoKernelMetaFn, MojoLoadError, MojoRmsEnergyFn, MojoRunKernelFn, MojoSimilarityFn,
    MojoV2KernelCountFn, MojoV2RunMultiFn, SEIS_MOJO_ABI_VERSION, SEIS_MOJO_ABI_VERSION_V2,
};
pub use spec::{AttributeKind, AttributeSpec};
pub use spectral::{
    AmplitudeSpectrum, GsdMode, IsaAtom, IsaConfig, IsaFrequencyGather, compute_amplitude_spectrum,
    compute_gsd_brick, compute_isa_trace, compute_low_freq_shadow_brick,
    narrow_rgb_frequencies_for_thickness, tuning_frequency_hz, tuning_thickness_ms,
};
