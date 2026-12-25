use std::path::{Path, PathBuf};

use seis_core::SurvInfo;
use seis_interp::{
    EvidenceItem, FaultSurface, GeologicalStructure, GeologicalSynthesis, GeometryRef, Horizon3D,
    HorizonTracker, PointSet3D, SeedPoint, StructureStatus, TrackerConfig, WellBore,
    default_color_for_structure_kind, parse_las_2_0, parse_well_markers_txt,
};
use seis_io::{BrickedVolume, VolumeStore};

/// Unified real Netherlands F3 3D survey + LAS wells + initial geological structures,
/// shared identically by both `seistect-gpui` and headless `WorkspaceKernel` / `seistect-mcp`.
pub struct LoadedF3Dataset {
    pub volume: Box<dyn VolumeStore>,
    pub sbrk_path: PathBuf,
    pub storage_label: String,
    pub header_text: String,
    pub status_msg: String,
    pub wells: Vec<WellBore>,
    pub horizons: Vec<Horizon3D>,
    pub faults: Vec<FaultSurface>,
    pub point_sets: Vec<PointSet3D>,
    pub structures: Vec<GeologicalStructure>,
    pub synthesis: GeologicalSynthesis,
    pub il_idx: usize,
    pub xl_idx: usize,
    pub z_idx: usize,
}

fn locate_f3_dir(workspace_root: Option<&Path>) -> Option<PathBuf> {
    if let Some(root) = workspace_root {
        let cand = root.join("data/f3");
        if cand.join("f3_netherlands_3d.sbrk").exists() {
            return Some(cand);
        }
    }
    let direct = PathBuf::from("data/f3");
    if direct.join("f3_netherlands_3d.sbrk").exists() {
        return Some(direct);
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            let cand = ancestor.join("data/f3");
            if cand.join("f3_netherlands_3d.sbrk").exists() {
                return Some(cand);
            }
        }
    }
    None
}

/// Convert real F3 Inline/Crossline numbers into fractional survey grid indices.
fn il_xl_to_grid(survey: &SurvInfo, il_num: f32, xl_num: f32) -> (f32, f32) {
    let il_f = ((il_num - survey.inline.start as f32) / survey.inline.step.max(1) as f32)
        .clamp(0.0, survey.n_il().saturating_sub(1) as f32);
    let xl_f = ((xl_num - survey.crossline.start as f32) / survey.crossline.step.max(1) as f32)
        .clamp(0.0, survey.n_xl().saturating_sub(1) as f32);
    (il_f, xl_f)
}

fn depth_to_z_idx(survey: &SurvInfo, depth_m: f32) -> f32 {
    ((depth_m - survey.z.start) / survey.z.step.max(1e-5))
        .clamp(0.0, survey.n_z().saturating_sub(1) as f32)
}

pub fn try_load_f3_dataset() -> Option<LoadedF3Dataset> {
    try_load_f3_dataset_from(None)
}

/// Load only the 4 real Netherlands F3 exploration wells (LAS logs + formation markers)
/// mapped into `survey` grid coordinates, without creating any legacy starter horizons or faults.
pub fn load_f3_wells_from_dir(f3_dir: &Path, survey: &SurvInfo) -> Vec<WellBore> {
    let well_specs: &[(&str, &str, f32, f32, [f32; 4])] = &[
        (
            "F02-1",
            "F02-1 (West Flank · Gas)",
            361.89,
            336.07,
            [1.0, 0.90, 0.22, 1.0],
        ),
        (
            "F06-1",
            "F06-1 (SW Clinoforms)",
            243.90,
            386.75,
            [0.32, 0.92, 1.0, 1.0],
        ),
        (
            "F03-4",
            "F03-4 (East Salt Flank)",
            441.58,
            1006.63,
            [0.35, 0.95, 0.58, 1.0],
        ),
        (
            "F03-2",
            "F03-2 (North Edge)",
            700.0,
            848.21,
            [0.98, 0.56, 0.82, 1.0],
        ),
    ];

    let raw_wells_dir = f3_dir.join("raw_wells");
    let mut wells = Vec::new();
    for &(code, display_name, il_num, xl_num, color) in well_specs {
        let las_path = raw_wells_dir.join(format!("{code}_logs.las"));
        if let Ok(las_text) = std::fs::read_to_string(&las_path) {
            let (il_f, xl_f) = il_xl_to_grid(survey, il_num, xl_num);
            if let Ok(mut wb) = parse_las_2_0(&las_text, display_name, il_f, xl_f, survey) {
                wb.name = display_name.to_string();
                wb.color = color;
                let markers_path = raw_wells_dir.join(format!("{code}_markers.txt"));
                if let Ok(m_text) = std::fs::read_to_string(&markers_path) {
                    wb.markers = parse_well_markers_txt(&m_text, survey);
                }
                wells.push(wb);
            }
        }
    }
    wells
}

/// Load the real open-source Netherlands Offshore F3 Block 3D seismic volume (`.sbrk` mmap)
/// along with all 4 real F3 exploration wells, tracked regional horizons, and unified starter
/// `GeologicalStructure`s (Horizons, Salt Diapir, Gas Sand, Fault) so both GUI and headless agents
/// share the exact same identifiers and geometry.
pub fn try_load_f3_dataset_from(workspace_root: Option<&Path>) -> Option<LoadedF3Dataset> {
    let f3_dir = locate_f3_dir(workspace_root)?;
    let sbrk_path = f3_dir.join("f3_netherlands_3d.sbrk");
    let vol = BrickedVolume::open(&sbrk_path).ok()?;
    let survey = vol.survey().clone();
    let brick_dim = vol.brick_dim();
    let wells = load_f3_wells_from_dir(&f3_dir, &survey);

    let full_brick = vol.read_brick(survey.full_sampling());
    let mut mpe_cfg = TrackerConfig::default();
    mpe_cfg.min_correlation = 0.62;
    mpe_cfg.max_dip_samples = 3;

    // Horizon 1: Mid-Miocene Unconformity (MMU)
    let mut hor_mmu = Horizon3D::new(
        "Mid-Miocene Unc. (MMU)",
        survey.n_il(),
        survey.n_xl(),
        [1.0, 0.78, 0.22, 0.95],
    );
    let (s1_il_f, s1_xl_f) = il_xl_to_grid(&survey, 362.0, 420.0);
    let s1_il = s1_il_f.round() as usize;
    let s1_xl = s1_xl_f.round() as usize;
    let s1_z = HorizonTracker::snap_seed(
        &full_brick,
        s1_il,
        s1_xl,
        depth_to_z_idx(&survey, 1245.0),
        &mpe_cfg,
    );
    hor_mmu.seeds.push(SeedPoint {
        il_idx: s1_il,
        xl_idx: s1_xl,
        z_idx: s1_z,
    });
    let mmu_picks = HorizonTracker::track_from_seeds(&full_brick, &mut hor_mmu, &mpe_cfg);

    // Horizon 2: Top Chalk / Base Tertiary
    let mut hor_chalk = Horizon3D::new(
        "Top Chalk / Base Tertiary",
        survey.n_il(),
        survey.n_xl(),
        [0.35, 0.78, 1.0, 0.92],
    );
    let (s2_il_f, s2_xl_f) = il_xl_to_grid(&survey, 400.0, 650.0);
    let s2_il = s2_il_f.round() as usize;
    let s2_xl = s2_xl_f.round() as usize;
    let s2_z = HorizonTracker::snap_seed(
        &full_brick,
        s2_il,
        s2_xl,
        depth_to_z_idx(&survey, 1580.0),
        &mpe_cfg,
    );
    hor_chalk.seeds.push(SeedPoint {
        il_idx: s2_il,
        xl_idx: s2_xl,
        z_idx: s2_z,
    });
    let chalk_picks = HorizonTracker::track_from_seeds(&full_brick, &mut hor_chalk, &mpe_cfg);
    hor_chalk.visible = false;

    let mut landmarks = PointSet3D::new("F3 North Sea Landmarks", [0.18, 0.92, 0.85, 1.0]);
    let target_specs: &[(&str, f32, f32, f32)] = &[
        ("F02-1 Gas Sand Tie (1058m)", 362.0, 336.0, 1058.0),
        ("F06-1 Foreset Clinoform (1151m)", 244.0, 387.0, 1151.0),
        ("F03-4 Mid-Miocene Unc. (1246m)", 442.0, 1007.0, 1246.0),
        ("NE Zechstein Salt Diapir (1420m)", 580.0, 1120.0, 1420.0),
    ];
    for &(label, il_n, xl_n, depth_m) in target_specs {
        let (il_f, xl_f) = il_xl_to_grid(&survey, il_n, xl_n);
        let z_f = depth_to_z_idx(&survey, depth_m);
        let amp = full_brick.get(
            (il_f.round() as usize).min(survey.n_il() - 1),
            (xl_f.round() as usize).min(survey.n_xl() - 1),
            (z_f.round() as usize).min(survey.n_z() - 1),
        );
        landmarks.add_point(il_f, xl_f, z_f, label.to_string(), amp);
    }

    let (init_il_f, init_xl_f) = il_xl_to_grid(&survey, 362.0, 680.0);
    let init_il = init_il_f.round() as usize;
    let init_xl = init_xl_f.round() as usize;
    let init_z = depth_to_z_idx(&survey, 1245.0).round() as usize;

    // Seed unified GeologicalStructure entries so users & agents immediately see
    // Horizons, Salt Diapir, and Gas Sand ready to highlight on one unified canvas.
    let (salt_il_f, salt_xl_f) = il_xl_to_grid(&survey, 580.0, 1120.0);
    let salt_z_f = depth_to_z_idx(&survey, 1420.0);
    let salt_c = [
        salt_il_f.round() as usize,
        salt_xl_f.round() as usize,
        salt_z_f.round() as usize,
    ];
    let (gas_il_f, gas_xl_f) = il_xl_to_grid(&survey, 362.0, 336.0);
    let gas_z_f = depth_to_z_idx(&survey, 1058.0);
    let gas_c = [
        gas_il_f.round() as usize,
        gas_xl_f.round() as usize,
        gas_z_f.round() as usize,
    ];

    let max_il = survey.n_il().saturating_sub(1);
    let max_xl = survey.n_xl().saturating_sub(1);
    let max_z = survey.n_z().saturating_sub(1);

    let mut st_mmu = GeologicalStructure::new(
        1,
        "Mid-Miocene Unc. (MMU)",
        "Horizon",
        [s1_il, s1_xl, s1_z.round() as usize],
    );
    st_mmu.color = hor_mmu.color;
    st_mmu.confidence = 0.88;
    st_mmu.roi_min = [0, 0, (s1_z.round() as usize).saturating_sub(12)];
    st_mmu.roi_max = [max_il, max_xl, ((s1_z.round() as usize) + 12).min(max_z)];
    st_mmu.summary = format!(
        "Regional Mid-Miocene Unconformity tracked across {mmu_picks} traces (~1245 m)."
    );
    st_mmu.conclusion =
        "Separates overlying prograding Eridanos clinoforms from lower Miocene polygonal-faulted shales."
            .to_string();
    st_mmu.attach_member(GeometryRef::Horizon(hor_mmu.name.clone()));
    st_mmu.evidence.push(EvidenceItem::detector(
        "Horizon",
        format!("{mmu_picks} MPE-tracked traces"),
        Some(mmu_picks as f32),
    ));

    let mut st_chalk = GeologicalStructure::new(
        2,
        "Top Chalk / Base Tertiary",
        "Horizon",
        [s2_il, s2_xl, s2_z.round() as usize],
    );
    st_chalk.color = hor_chalk.color;
    st_chalk.confidence = 0.80;
    st_chalk.roi_min = [0, 0, (s2_z.round() as usize).saturating_sub(14)];
    st_chalk.roi_max = [max_il, max_xl, ((s2_z.round() as usize) + 14).min(max_z)];
    st_chalk.summary = format!("Deep Top Chalk / Base Tertiary reflector ({chalk_picks} traces).");
    st_chalk.conclusion = "Domed upward along NE Zechstein salt flanks.".to_string();
    st_chalk.attach_member(GeometryRef::Horizon(hor_chalk.name.clone()));

    let mut st_salt = GeologicalStructure::new(3, "NE Zechstein Salt Diapir", "Salt Diapir", salt_c);
    st_salt.status = StructureStatus::Proposed;
    st_salt.confidence = 0.78;
    st_salt.roi_min = [
        salt_c[0].saturating_sub(18),
        salt_c[1].saturating_sub(24),
        salt_c[2].saturating_sub(28),
    ];
    st_salt.roi_max = [
        (salt_c[0] + 18).min(max_il),
        (salt_c[1] + 24).min(max_xl),
        (salt_c[2] + 35).min(max_z),
    ];
    st_salt.summary =
        "Permian Zechstein salt uplift in NE quadrant (chaotic low-coherence core + upturned flanking beds)."
            .to_string();
    st_salt.conclusion =
        "Primary structural driver creating crestal normal faults and updip flank traps; verify with Coherence/Chaos 3D scan."
            .to_string();
    st_salt.attach_member(GeometryRef::RoiBox {
        min: st_salt.roi_min,
        max: st_salt.roi_max,
    });
    st_salt.related_structures = vec!["Top Chalk / Base Tertiary".into()];

    let mut st_gas = GeologicalStructure::new(4, "F02-1 Shallow Gas Show", "Gas Show", gas_c);
    st_gas.color = default_color_for_structure_kind("Gas Show");
    st_gas.status = StructureStatus::Proposed;
    st_gas.confidence = 0.82;
    st_gas.roi_min = [
        gas_c[0].saturating_sub(12),
        gas_c[1].saturating_sub(14),
        gas_c[2].saturating_sub(10),
    ];
    st_gas.roi_max = [
        (gas_c[0] + 12).min(max_il),
        (gas_c[1] + 14).min(max_xl),
        (gas_c[2] + 10).min(max_z),
    ];
    st_gas.summary =
        "High-amplitude shallow bright-spot anomaly near 1058 m in West Flank clinoform sands."
            .to_string();
    st_gas.conclusion =
        "Classic biogenic shallow gas DHI; verify polarity, sweetness, and underlying velocity/gas chimney signature."
            .to_string();
    st_gas.attach_member(GeometryRef::RoiBox {
        min: st_gas.roi_min,
        max: st_gas.roi_max,
    });
    st_gas.related_structures = vec!["Mid-Miocene Unc. (MMU)".into()];

    let synthesis = GeologicalSynthesis {
        summary: "Netherlands Offshore F3 Block: prograding Miocene–Pliocene Eridanos clinoforms above Mid-Miocene Unconformity (MMU), deformed by a NE Zechstein salt diapir with shallow bright-spot gas shows.".to_string(),
        structural_style: "Halokinetic salt diapirism (NE quadrant) + crestal & polygonal normal faulting.".to_string(),
        fluid_and_dhi_notes: "West Flank shallow bright spots (~1058 m) consistent with biogenic gas sands above deeper gas chimney pathways.".to_string(),
        uncertainties: vec![
            "Exact 3D salt-flank boundary needs Coherence/Chaos multi-attribute scan.".into(),
            "Fault network throw & connectivity across MMU not yet mapped in 3D.".into(),
        ],
        recommended_next_steps: vec![
            "Compute GST Dip + Coherence/Chaos and run seismic_structure_scan for Salt Diapir & Fault Zones.".into(),
            "Run Sweetness & Spectral RGB to delineate Gas Shows and channelized clinoform sands.".into(),
        ],
        updated_by: "SeisTect Starter F3 Synthesis".to_string(),
        story: None,
    };

    let header_text = format!(
        "NETHERLANDS OFFSHORE F3 BLOCK — REAL 3D SEISMIC & WELL LOGS\n\
         Source: Dutch Government / NLOG via dGB Open Seismic Repository (CC-BY-SA 3.0)\n\
         Depth-converted 3D cube: Alaudah et al. (2019) Benchmark (MIT License)\n\
         Real LAS 2.0 Wells: SEG Tutorials (F02-1, F06-1, F03-4, F03-2 — GR, DT, RHOB, PHIE, AI)\n\
         CRS: ED50 / UTM Zone 31N (EPSG:23031)\n\n\
         SURVEY EXTENT:\n\
         - Inlines: {}..{} (step {}, {} slices)  |  Crosslines: {}..{} (step {}, {} slices)\n\
         - Vertical Domain: Depth {:.0}..{:.0} m ({} samples, dz = {:.2} m)\n\
         - Storage: Zero-copy memory-mapped {}^3 bricked cube ({})",
        survey.inline.start,
        survey.inline.stop,
        survey.inline.step,
        survey.n_il(),
        survey.crossline.start,
        survey.crossline.stop,
        survey.crossline.step,
        survey.n_xl(),
        survey.z.start,
        survey.z.stop(),
        survey.n_z(),
        survey.z.step,
        brick_dim,
        sbrk_path.display()
    );

    let status_msg = format!(
        "Loaded Real Netherlands F3 3D ({}×{}×{}) · {} wells · {} structures",
        survey.n_il(),
        survey.n_xl(),
        survey.n_z(),
        wells.len(),
        4
    );

    let abs_sbrk_path = std::fs::canonicalize(&sbrk_path).unwrap_or(sbrk_path);
    Some(LoadedF3Dataset {
        volume: Box::new(vol),
        sbrk_path: abs_sbrk_path,
        storage_label: format!("F3 MMAP {brick_dim}³"),
        header_text,
        status_msg,
        wells,
        horizons: vec![hor_mmu, hor_chalk],
        faults: vec![FaultSurface::new("F3 Fault-1", [0.95, 0.28, 0.72, 0.85])],
        point_sets: vec![landmarks],
        structures: vec![st_mmu, st_chalk, st_salt, st_gas],
        synthesis,
        il_idx: init_il,
        xl_idx: init_xl,
        z_idx: init_z,
    })
}
