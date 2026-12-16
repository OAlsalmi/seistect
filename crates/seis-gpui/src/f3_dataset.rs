use std::path::PathBuf;

use seis_core::SurvInfo;
use seis_interp::{
    FaultSurface, Horizon3D, HorizonTracker, PointSet3D, SeedPoint, TrackerConfig, WellBore,
    parse_las_2_0, parse_well_markers_txt,
};
use seis_io::{BrickedVolume, VolumeStore};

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
    pub il_idx: usize,
    pub xl_idx: usize,
    pub z_idx: usize,
}

fn locate_f3_dir() -> Option<PathBuf> {
    let direct = PathBuf::from("data/f3");
    if direct.join("f3_netherlands_3d.sbrk").exists() {
        return Some(direct);
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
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

/// Load the real open-source Netherlands Offshore F3 Block 3D seismic volume (`.sbrk` mmap)
/// along with all 4 real F3 exploration wells (`F02-1`, `F06-1`, `F03-4`, `F03-2`) from
/// authentic LAS 2.0 wireline logs & stratigraphic formation markers.
pub fn try_load_f3_dataset() -> Option<LoadedF3Dataset> {
    let f3_dir = locate_f3_dir()?;
    let sbrk_path = f3_dir.join("f3_netherlands_3d.sbrk");
    let vol = BrickedVolume::open(&sbrk_path).ok()?;
    let survey = vol.survey().clone();
    let brick_dim = vol.brick_dim();

    // Load all 4 real F3 wells from LAS 2.0 logs + real formation markers at exact F3 coordinates
    // derived from ED50 / UTM Zone 31N affine navigation in official F3 `.survey`:
    //   F02-1: (606554, 6080126) -> IL 361.89, XL 336.07
    //   F06-1: (607903, 6077213) -> IL 243.90, XL 386.75
    //   F03-4: (623256, 6082586) -> IL 441.58, XL 1006.63
    //   F03-2: (619101, 6089491) -> IL 722.33, XL 848.21 (projected to N-edge IL 700)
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
            let (il_f, xl_f) = il_xl_to_grid(&survey, il_num, xl_num);
            if let Ok(mut wb) = parse_las_2_0(&las_text, display_name, il_f, xl_f, &survey) {
                wb.name = display_name.to_string();
                wb.color = color;
                let markers_path = raw_wells_dir.join(format!("{code}_markers.txt"));
                if let Ok(m_text) = std::fs::read_to_string(&markers_path) {
                    wb.markers = parse_well_markers_txt(&m_text, &survey);
                }
                wells.push(wb);
            }
        }
    }

    // Track 2 real regional North Sea horizons with MPE auto-tracker seeded on real reflectors
    let full_brick = vol.read_brick(survey.full_sampling());
    let mut mpe_cfg = TrackerConfig::default();
    mpe_cfg.min_correlation = 0.62;
    mpe_cfg.max_dip_samples = 3;

    // Horizon 1: Mid-Miocene Unconformity (MMU, ~1245 m near F02-1 & F03-4)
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

    // Horizon 2: Top Chalk / Base Tertiary (~1640 m in central basin)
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
    let _ = HorizonTracker::track_from_seeds(&full_brick, &mut hor_chalk, &mpe_cfg);
    hor_chalk.visible = false;

    // Real F3 North Sea geological landmarks & prospect targets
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

    // Center slices right on F02-1 inline (IL 362), mid-basin crossline, and MMU depth
    let (init_il_f, init_xl_f) = il_xl_to_grid(&survey, 362.0, 680.0);
    let init_il = init_il_f.round() as usize;
    let init_xl = init_xl_f.round() as usize;
    let init_z = depth_to_z_idx(&survey, 1245.0).round() as usize;

    let header_text = format!(
        "NETHERLANDS OFFSHORE F3 BLOCK — REAL 3D SEISMIC & WELL LOGS\n\
         Source: Dutch Government / NLOG via dGB Open Seismic Repository (CC-BY-SA 3.0)\n\
         Depth-converted 3D cube: Alaudah et al. (2019) Benchmark (MIT License)\n\
         Real LAS 2.0 Wells: SEG Tutorials (F02-1, F06-1, F03-4, F03-2 — GR, DT, RHOB, PHIE, AI)\n\
         CRS: ED50 / UTM Zone 31N (EPSG:23031)\n\n\
         SURVEY EXTENT:\n\
         - Inlines: {}..{} (step {}, {} slices)  |  Crosslines: {}..{} (step {}, {} slices)\n\
         - Vertical Domain: Depth {:.0}..{:.0} m ({} samples, dz = {:.2} m)\n\
         - Storage: Zero-copy memory-mapped {}^3 bricked cube ({})\n\n\
         GEOLOGY TO EXPLORE:\n\
         - Sigmoidal deltaic clinoform foresets (1005..1250 m)\n\
         - Mid-Miocene Unconformity (MMU) & polygonal faults\n\
         - Zechstein Permian Salt Diapir uplift in the NE quadrant (XL > 1000)\n\
         - 4 real North Sea exploration wells with wireline logs & formation tops",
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
        "Loaded Real Netherlands F3 3D ({}×{}×{}) · {} real LAS wells · MMU tracked {} traces",
        survey.n_il(),
        survey.n_xl(),
        survey.n_z(),
        wells.len(),
        mmu_picks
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
        il_idx: init_il,
        xl_idx: init_xl,
        z_idx: init_z,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_real_netherlands_f3_volume_and_four_las_wells() {
        // Locate data/f3 relative to workspace root during cargo test.
        let ws_f3 = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/f3");
        if !ws_f3.join("f3_netherlands_3d.sbrk").exists() {
            return;
        }
        let prev = std::env::current_dir().unwrap();
        std::env::set_current_dir(ws_f3.join("../..")).unwrap();
        let loaded = try_load_f3_dataset().expect("real F3 dataset should load cleanly");
        std::env::set_current_dir(prev).unwrap();

        let s = loaded.volume.survey();
        assert_eq!((s.n_il(), s.n_xl(), s.n_z()), (151, 226, 255));
        assert_eq!(loaded.wells.len(), 4);
        for w in &loaded.wells {
            assert!(w.logs.len() >= 5, "well {} missing curves", w.name);
            assert_eq!(w.logs[0].name, "GR");
            assert!(!w.markers.is_empty(), "well {} missing formation markers", w.name);
            assert!(
                w.logs[0].values.iter().any(|v| v.is_finite()),
                "well {} GR has no finite values",
                w.name
            );
        }
        assert!(loaded.horizons[0].pick_count() > 200);
        assert_eq!(loaded.point_sets[0].points.len(), 4);
    }
}
