pub mod bricked;
pub mod project;
pub mod random_line;
pub mod registry;
pub mod segy;
pub mod synthetic;
pub mod volume;

pub use bricked::{BrickedError, BrickedVolume, BrickedVolumeWriter, DEFAULT_BRICK_DIM};
pub use project::{
    DEFAULT_AUTO_SPILL_TOTAL_RAM_BYTES, DEFAULT_AUTO_SPILL_VOLUME_BYTES, PROJECT_DIR_EXT,
    PROJECT_MANIFEST_NAME, ProjectLockInfo, ProjectStorageStats, ProjectWorkspace,
    RecentProjectEntry, format_bytes, load_recent_projects, read_f32_vec, record_recent_project,
    remove_recent_project, sanitize_slug, unix_now, write_bytes_atomic, write_f32_slice_atomic,
    write_json_atomic,
};
pub use random_line::{RandomLineSection, extract_random_line};
pub use registry::{
    FlatteningSet, SharedVolume, VolumeBacking, VolumeEntry, VolumeId, VolumeMeta, VolumeRegistry,
    VolumeRole, collect_flattening_sets, find_paired_flattened_in, find_paired_rgt_in,
    flattening_set_short_label, rgt_pair_key,
};
pub use segy::{
    SegyBinaryHeader, SegyBrickedImportResult, SegyError, SegyHeaderMapping, SegyImportResult,
    ibm_to_ieee_f32, import_segy_to_bricked, import_segy_to_bricked_with_progress, load_segy_file,
    load_segy_reader, write_segy_file,
};
pub use synthetic::{SyntheticConfig, generate_synthetic_volume};
pub use volume::{InMemoryVolume, VolumeStats, VolumeStore};
