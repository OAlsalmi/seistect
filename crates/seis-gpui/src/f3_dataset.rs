pub use seis_agent::datasets::try_load_f3_dataset;

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use seis_agent::try_load_f3_dataset_from;

    #[test]
    fn loads_real_netherlands_f3_volume_and_four_las_wells() {
        let ws_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !ws_root.join("data/f3/f3_netherlands_3d.sbrk").exists() {
            return;
        }
        let loaded = try_load_f3_dataset_from(Some(&ws_root))
            .expect("real F3 dataset should load cleanly");
        let s = loaded.volume.survey();
        assert_eq!((s.n_il(), s.n_xl(), s.n_z()), (151, 226, 255));
        assert_eq!(loaded.wells.len(), 4);
        assert!(loaded.horizons[0].pick_count() > 200);
        assert_eq!(loaded.point_sets[0].points.len(), 4);
        assert!(loaded.structures.len() >= 4);
    }
}
