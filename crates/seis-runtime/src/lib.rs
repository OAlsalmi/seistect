pub mod builtin_ops;
pub mod extra_ops;
pub mod job_manager;
pub mod operator;
pub mod phase3_ops;
pub mod workspace;

pub use builtin_ops::{
    BuildHorizonRgtOperator, DiscoveryScanOperator, FaultCutoffsOperator, GridHorizonOperator,
    TrackHorizonOperator, TransformObjectsRgtOperator, UnflattenVolumeOperator,
    build_default_catalog,
};
pub use extra_ops::{
    DetectGasDhiOperator, DetectHorizonClosuresOperator, DetectSaltDiapirsOperator,
    ExtractChannelsOperator, ExtractFaultSurfacesOperator, ExtractGeobodiesOperator,
    FrequencyForwardModelOperator, FullSurveyAutoPipelineOperator, HorizonAttributeMapOperator,
    HorizonIsopachOperator, MakeHorizonSurfaceOperator, ReconVolume, SpectrumQcOperator,
    StructureScanOperator, VerifyHorizonOracleOperator, VerifyRgtOracleOperator,
    VerifyWellTieOracleOperator, extract_horizon_attribute_streaming_store, read_recon_volume,
    read_recon_volume_full_z, read_well_local_brick, register_extra_operators,
};
pub use job_manager::{JobEvent, JobId, JobManager, JobOrigin, JobRecord, JobStatus};
pub use operator::{
    ExecutionPlan, InputBinding, Operator, OperatorRequest, RegistryBrickOperator,
    RegistryGlobalPluginOperator, RegistryGridOperator, RuntimeCatalog,
};
pub use phase3_ops::{
    AntTrackingOperator, ColoredInversionOperator, DtwWellTieOperator, MultiAttribPcaOperator,
    MultiHorizonRgtOperator, SeismicFaciesOperator, compute_solver_grid_strides,
    register_phase3_operators,
};
pub use workspace::{DeltaVolumeOutput, UiCommitHints, WorkspaceDelta, WorkspaceReadView};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use seis_core::{ColormapPreset, SurvInfo};
    use seis_io::{
        SyntheticConfig, VolumeRegistry, VolumeRole, VolumeStore, generate_synthetic_volume,
    };
    use seis_ops::{
        BrickKernel, BrickView, BrickViewMut, DisplayHints, ExecutionHint, JobClass, KernelCtx,
        KernelMeta, OpError, OperatorCategory, OperatorDescriptor, OperatorId, OperatorRegistry,
        OutputStorage, ParamMap, ParamSpec, ParamValue, PortSpec, SafetyTier,
    };

    use super::*;

    struct SlowScaleKernel {
        desc: OperatorDescriptor,
    }

    impl SlowScaleKernel {
        fn new() -> Self {
            Self {
                desc: OperatorDescriptor {
                    id: OperatorId::new("test.runtime.scale"),
                    version: 1,
                    name: "Test Scale".into(),
                    category: OperatorCategory::AmplitudeEnergy,
                    description: "Scales amplitude with cancellation support".into(),
                    safety_tier: SafetyTier::InterpretationEdit,
                    job_class: JobClass::ComputeHeavy,
                    inputs: vec![PortSpec::volume("seismic", "Seismic")],
                    outputs: vec![PortSpec::volume_styled(
                        "scaled",
                        "Scaled",
                        VolumeRole::Attribute,
                        ColormapPreset::SeismicRwb,
                        true,
                    )],
                    params: vec![ParamSpec::float("factor", "Factor", 2.0, 0.1, 10.0)],
                    execution: ExecutionHint::Pointwise,
                    display: DisplayHints::default(),
                    aliases: vec!["test_scale".into()],
                    doc: None,
                },
            }
        }
    }

    impl KernelMeta for SlowScaleKernel {
        fn descriptor(&self) -> &OperatorDescriptor {
            &self.desc
        }
    }

    impl BrickKernel for SlowScaleKernel {
        type Prepared = f32;

        fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
            Ok(params.get_f32("factor", 2.0))
        }

        fn eval_tile(
            &self,
            prepared: &Self::Prepared,
            inputs: &[BrickView<'_>],
            outputs: &mut [BrickViewMut<'_>],
            ctx: &KernelCtx<'_>,
        ) -> Result<(), OpError> {
            ctx.check_cancelled()?;
            for (d, &s) in outputs[0].data.iter_mut().zip(inputs[0].data.iter()) {
                *d = s * *prepared;
            }
            Ok(())
        }
    }

    fn test_ws() -> WorkspaceReadView {
        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 12,
            n_xl: 12,
            n_z: 24,
            ..Default::default()
        }));
        let reg = VolumeRegistry::new("Synth", VolumeRole::SeismicRaw, "RAM", "test", vol);
        WorkspaceReadView::from_registry_and_interp(
            &reg,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            0,
        )
    }

    #[test]
    fn runtime_catalog_executes_brick_kernel_via_job_manager_and_returns_delta() {
        let ops = Arc::new(OperatorRegistry::new());
        ops.register_brick_kernel(Arc::new(SlowScaleKernel::new()));
        let catalog = RuntimeCatalog::new(ops);
        let op = catalog
            .resolve_operator("test_scale", seis_ops::BackendPolicy::AutoFastest)
            .expect("resolve via alias");

        let (jm, rx) = JobManager::new();
        let req = OperatorRequest::new("test.runtime.scale")
            .with_params(ParamMap::new().with("factor", ParamValue::Float(4.0)))
            .activate(true);
        let (job_id, _cancel) = jm
            .submit_operator(
                op,
                req,
                test_ws(),
                OutputStorage::InMemory,
                JobOrigin::UserUi,
                None,
            )
            .expect("submit succeeds");

        let mut finished_delta: Option<WorkspaceDelta> = None;
        while let Ok(ev) = rx.recv_blocking() {
            if let JobEvent::Finished { id, result, .. } = ev
                && id == job_id
            {
                finished_delta = Some(result.expect("job succeeded"));
                break;
            }
        }
        let delta = finished_delta.expect("received delta");
        assert_eq!(delta.upsert_volumes.len(), 1);
        assert_eq!(delta.ui_hints.activate_volume_index, Some(0));
    }

    #[test]
    fn job_manager_serializes_heavy_lane_cancels_queued_and_isolates_panics() {
        let (jm, rx) = JobManager::new();

        // 1. Submit a heavy job that waits briefly so a second heavy job queues behind it.
        let (j1, _c1) = jm.submit_closure(
            "test.heavy.1",
            "Heavy 1",
            JobClass::ComputeHeavy,
            JobOrigin::UserUi,
            OutputStorage::InMemory,
            |ctx| {
                for _ in 0..10 {
                    ctx.check_cancelled()?;
                    std::thread::sleep(Duration::from_millis(8));
                }
                Ok(WorkspaceDelta::empty(
                    OperatorId::new("test.heavy.1"),
                    "Heavy 1",
                    SafetyTier::ReadOnly,
                ))
            },
        );
        let (j2, _c2) = jm.submit_closure(
            "test.heavy.2",
            "Heavy 2 (Queued)",
            JobClass::ComputeHeavy,
            JobOrigin::UserUi,
            OutputStorage::InMemory,
            |_ctx| {
                Ok(WorkspaceDelta::empty(
                    OperatorId::new("test.heavy.2"),
                    "Heavy 2",
                    SafetyTier::ReadOnly,
                ))
            },
        );
        // Cancel queued job j2 immediately!
        assert!(jm.cancel(j2));

        // 2. Submit a panicking InteractiveFast job — must NOT poison JobManager!
        let (j3, _c3) = jm.submit_closure(
            "test.panic",
            "Panicker",
            JobClass::InteractiveFast,
            JobOrigin::UserUi,
            OutputStorage::InMemory,
            |_ctx| -> Result<WorkspaceDelta, OpError> {
                panic!("simulated kernel panic");
            },
        );

        let mut got_j1 = false;
        let mut got_j2_cancel = false;
        let mut got_j3_panic = false;
        while !(got_j1 && got_j2_cancel && got_j3_panic) {
            let ev = rx.recv_blocking().expect("event channel open");
            if let JobEvent::Finished { id, result, .. } = ev {
                if id == j1 {
                    assert!(result.is_ok());
                    got_j1 = true;
                } else if id == j2 {
                    assert!(matches!(result, Err(OpError::Cancelled)));
                    got_j2_cancel = true;
                } else if id == j3 {
                    assert!(matches!(result, Err(OpError::Panic(_))));
                    got_j3_panic = true;
                }
            }
        }
        assert!(!jm.has_pending_jobs());
    }

    #[test]
    fn default_catalog_runs_multi_output_gst_gridding_and_dynamic_abi_v3_plugin() {
        let catalog = build_default_catalog(None);
        let all = catalog.catalog(None, None);
        assert!(
            all.len() >= 45,
            "expected >= 45 built-in operators (23 BrickKernels + 2 GridKernel2Ds + 20 Tier-2), got {}",
            all.len()
        );

        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 20,
            n_xl: 20,
            n_z: 32,
            ..Default::default()
        }));
        let reg = VolumeRegistry::new("Synth", VolumeRole::SeismicRaw, "RAM", "test", vol.clone());
        let mut hor = seis_interp::Horizon3D::new("TopReservoir", 20, 20, [0.2, 0.9, 0.5, 1.0]);
        for il in 2..18 {
            for xl in 2..18 {
                if (il == 10 || il == 11) && (xl == 10 || xl == 11) {
                    continue; // leave small interior hole for gridding
                }
                hor.set(il, xl, 14.0 + 0.1 * (il as f32));
            }
        }
        let ws = WorkspaceReadView::from_registry_and_interp(
            &reg,
            vec![hor],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            0,
        );

        let (jm, rx) = JobManager::new();

        // 1. Run 5-cube GST Dip streaming to .sbrk via default catalog!
        let gst_dir = std::env::temp_dir().join(format!("seis_rt_gst_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&gst_dir);
        let gst_op = catalog
            .resolve_operator("gst_dip_set", seis_ops::BackendPolicy::AutoFastest)
            .expect("resolve gst_dip_set");
        let (gst_id, _) = jm
            .submit_operator(
                gst_op,
                OperatorRequest::new("seis.attrib.gst_dip_set").activate(true),
                ws.clone(),
                OutputStorage::BrickedDir {
                    dir: gst_dir.clone(),
                    brick_dim: 16,
                },
                JobOrigin::UserUi,
                None,
            )
            .expect("submit gst");

        // 2. Run Horizon Gridding concurrently on InteractiveFast lane!
        let grid_op = catalog
            .resolve_operator("grid_horizon", seis_ops::BackendPolicy::AutoFastest)
            .expect("resolve grid_horizon");
        let (grid_id, _) = jm
            .submit_operator(
                grid_op,
                OperatorRequest::new("seis.interp.grid_horizon").with_params(
                    ParamMap::new()
                        .with("horizon_name", ParamValue::String("TopReservoir".into()))
                        .with("algorithm", ParamValue::Enum("minimum_curvature".into()))
                        .with("scope", ParamValue::Enum("only_holes".into())),
                ),
                ws.clone(),
                OutputStorage::InMemory,
                JobOrigin::UserUi,
                None,
            )
            .expect("submit gridding");

        let mut gst_ok = false;
        let mut grid_ok = false;
        while !(gst_ok && grid_ok) {
            if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap() {
                if id == gst_id {
                    let delta = result.expect("gst succeeded");
                    assert_eq!(delta.upsert_volumes.len(), 5, "GST emits 5 .sbrk volumes");
                    gst_ok = true;
                } else if id == grid_id {
                    let delta = result.expect("gridding succeeded");
                    assert_eq!(delta.upsert_horizons.len(), 1);
                    assert!(delta.upsert_horizons[0].get(10, 10).is_some());
                    grid_ok = true;
                }
            }
        }
        let _ = std::fs::remove_dir_all(&gst_dir);

        // 3. Compile & dlopen the real native ABI v3 C plugin (`mojo/reference_c_v3_plugin.c`) if clang/gcc exists!
        let c_src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mojo/reference_c_v3_plugin.c");
        let compiler = ["clang", "gcc"].into_iter().find(|cc| {
            std::process::Command::new(cc)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
        });
        if let Some(cc) = compiler
            && c_src.exists()
        {
            let so_path =
                std::env::temp_dir().join(format!("seistect_v3_test_{}.so", std::process::id()));
            let out = std::process::Command::new(cc)
                .args(["-O2", "-fPIC", "-shared"])
                .arg(&c_src)
                .args(["-lm", "-o"])
                .arg(&so_path)
                .output()
                .expect("run C compiler");
            assert!(
                out.status.success(),
                "C compile failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );

            let bundle = seis_ops::LoadedPlugin::load(&so_path).expect("load ABI v3 .so");
            assert_eq!(bundle.plugin.abi_version, seis_ops::SEIS_PLUGIN_ABI_V3);
            assert_eq!(bundle.brick_kernels.len(), 3);
            assert_eq!(bundle.grid_kernels.len(), 1);
            assert_eq!(bundle.global_ops.len(), 1);

            let pid = catalog.ops.mount_plugin(bundle);

            // Verify ABI v3 RMS matches Rust CPU bit-for-bit!
            let rust_rms = catalog
                .ops
                .resolve_brick_kernel(
                    "seis.attrib.rms_energy",
                    seis_ops::BackendPolicy::Force(seis_ops::BackendKind::RustCpu),
                )
                .expect("rust rms");
            let mojo_rms = catalog
                .ops
                .resolve_brick_kernel(
                    "seis.attrib.rms_energy",
                    seis_ops::BackendPolicy::Force(seis_ops::BackendKind::MojoCpu),
                )
                .expect("mojo v3 rms");
            let full_brick = vol.read_brick(vol.survey().full_sampling());
            let rep = seis_ops::verify_brick_kernel(
                mojo_rms.as_ref(),
                Some(rust_rms.as_ref()),
                &[&full_brick],
                &ParamMap::new().with("half_window", ParamValue::Int(4)),
                vol.survey(),
                1e-4,
            )
            .expect("verify parity");
            assert!(rep.passed, "ABI v3 RMS parity failed: {rep:?}");

            // Verify ABI v3 GlobalVolume multi-output 3D Flattener via JobManager!
            let flat_op = catalog
                .resolve_operator("mojo.rgt.native_flatten", seis_ops::BackendPolicy::AutoFastest)
                .expect("resolve native ABI v3 flattener");
            let (flat_id, _) = jm
                .submit_operator(
                    flat_op,
                    OperatorRequest::new("mojo.rgt.native_flatten").with_params(
                        ParamMap::new().with("use_active_horizon_barrier", ParamValue::Bool(true)),
                    ),
                    ws.clone(),
                    OutputStorage::InMemory,
                    JobOrigin::UserUi,
                    None,
                )
                .expect("submit native flattener");
            loop {
                if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                    && id == flat_id
                {
                    let delta = result.expect("native v3 flattener succeeded");
                    assert_eq!(delta.upsert_volumes.len(), 2, "Flattener emits Flattened + RGT");
                    assert_eq!(delta.upsert_volumes[0].role, VolumeRole::Flattened);
                    assert_eq!(delta.upsert_volumes[1].role, VolumeRole::RelativeGeologicTime);
                    break;
                }
            }

            // Verify ABI v3 2D surface smooth kernel via JobManager!
            let smooth_op = catalog
                .resolve_operator("seis.surface.fault_smooth", seis_ops::BackendPolicy::PreferMojo)
                .expect("resolve ABI v3 surface smooth");
            let (sm_id, _) = jm
                .submit_operator(
                    smooth_op,
                    OperatorRequest::new("seis.surface.fault_smooth")
                        .with_params(ParamMap::new().with("passes", ParamValue::Int(2))),
                    ws,
                    OutputStorage::InMemory,
                    JobOrigin::UserUi,
                    None,
                )
                .expect("submit surface smooth");
            loop {
                if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                    && id == sm_id
                {
                    let delta = result.expect("ABI v3 surface smooth succeeded");
                    assert_eq!(delta.upsert_horizons.len(), 1);
                    break;
                }
            }

            catalog.ops.unmount_plugin(pid);
            let _ = std::fs::remove_file(&so_path);
        }
    }

    #[test]
    fn newly_wrapped_brick_kernels_and_live_slice_mapping_succeed() {
        let catalog = build_default_catalog(None);
        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 12,
            n_xl: 12,
            n_z: 32,
            ..Default::default()
        }));
        let reg = VolumeRegistry::new("Synth", VolumeRole::SeismicRaw, "RAM", "test", vol.clone());
        let ws = WorkspaceReadView::from_registry_and_interp(
            &reg,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            0,
        );

        let (jm, rx) = JobManager::new();
        let cases = [
            ("seis.attrib.low_freq_shadow", 1usize),
            ("seis.attrib.gsd_rgb_cubes", 3usize),
            ("seis.attrib.glcm_texture", 4usize),
            ("seis.attrib.isa_dominant_freq", 2usize),
        ];
        for (op_id, expected_outs) in cases {
            let op = catalog
                .resolve_operator(op_id, seis_ops::BackendPolicy::AutoFastest)
                .unwrap_or_else(|e| panic!("resolve {op_id}: {e}"));
            let (jid, _) = jm
                .submit_operator(
                    op,
                    OperatorRequest::new(op_id),
                    ws.clone(),
                    OutputStorage::InMemory,
                    JobOrigin::UserUi,
                    None,
                )
                .unwrap_or_else(|e| panic!("submit {op_id}: {e}"));
            loop {
                if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                    && id == jid
                {
                    let delta = result.unwrap_or_else(|e| panic!("{op_id} failed: {e}"));
                    assert_eq!(
                        delta.upsert_volumes.len(),
                        expected_outs,
                        "{op_id} output count mismatch"
                    );
                    for out in &delta.upsert_volumes {
                        let b = out.store.read_brick(out.store.survey().full_sampling());
                        assert!(
                            b.data.iter().all(|v| v.is_finite()),
                            "{op_id} emitted non-finite values in '{}'",
                            out.name
                        );
                    }
                    break;
                }
            }
        }

        // Verify every built-in live AttributeKind preset resolves through OperatorRegistry!
        let mut engine = seis_attrib::AttributeEngine::default();
        for preset in seis_attrib::AttributeKind::presets() {
            if matches!(
                preset,
                seis_attrib::AttributeKind::RawAmplitude | seis_attrib::AttributeKind::Custom { .. }
            ) {
                continue;
            }
            let (op_id, params) = seis_attrib::attribute_kind_to_operator_call(&preset)
                .unwrap_or_else(|| panic!("preset {preset:?} missing operator mapping"));
            let slice = engine
                .get_slice_for_operator(
                    &catalog.ops,
                    op_id,
                    &params,
                    seis_ops::BackendPolicy::AutoFastest,
                    std::slice::from_ref(&vol),
                    seis_core::SliceAxis::Inline,
                    6,
                )
                .unwrap_or_else(|e| panic!("live slice for {op_id} failed: {e}"));
            assert!(
                slice.values.iter().all(|v| v.is_finite()),
                "live slice for {op_id} had non-finite samples"
            );
        }
    }

    #[test]
    fn newly_registered_tier2_qc_surface_and_detection_operators_run_via_job_manager() {
        let catalog = build_default_catalog(None);
        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 20,
            n_xl: 20,
            n_z: 32,
            ..Default::default()
        }));
        let reg = VolumeRegistry::new("Synth", VolumeRole::SeismicRaw, "RAM", "test", vol);
        let mut hor = seis_interp::Horizon3D::new("TopSand", 16, 16, [0.2, 0.9, 0.5, 1.0]);
        for il in 1..15 {
            for xl in 1..15 {
                if il == 8 && xl == 8 {
                    continue;
                }
                let r2 = ((il as f32 - 8.0).powi(2) + (xl as f32 - 8.0).powi(2)) * 0.08;
                hor.set(il, xl, 12.0 + r2);
            }
        }
        let ws = WorkspaceReadView::from_registry_and_interp(
            &reg,
            vec![hor],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            0,
        );

        let (jm, rx) = JobManager::new();
        for op_id in [
            "seis.qc.spectrum",
            "seis.qc.verify_horizon",
            "seis.interp.make_surface",
            "seis.surface.horizon_attribute",
            "seis.detect.extract_faults",
            "seis.detect.horizon_closures",
            "seis.detect.extract_geobodies",
            "seis.detect.full_survey_pipeline",
        ] {
            let op = catalog
                .resolve_operator(op_id, seis_ops::BackendPolicy::AutoFastest)
                .unwrap_or_else(|e| panic!("resolve {op_id}: {e}"));
            let (jid, _) = jm
                .submit_operator(
                    op,
                    OperatorRequest::new(op_id),
                    ws.clone(),
                    OutputStorage::InMemory,
                    JobOrigin::UserUi,
                    None,
                )
                .unwrap_or_else(|e| panic!("submit {op_id}: {e}"));
            loop {
                if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                    && id == jid
                {
                    let delta = result.unwrap_or_else(|e| panic!("{op_id} failed: {e}"));
                    assert!(
                        delta.report_json.is_object(),
                        "{op_id} must emit JSON report object"
                    );
                    if op_id == "seis.interp.make_surface" {
                        assert_eq!(delta.upsert_horizons.len(), 1);
                        assert!(delta.upsert_horizons[0].get(8, 8).is_some());
                    }
                    if op_id == "seis.detect.full_survey_pipeline" {
                        assert!(delta.update_synthesis.is_some());
                        assert!(!delta.upsert_volumes.is_empty());
                    }
                    break;
                }
            }
        }
    }

    #[test]
    fn all_66_builtin_operators_have_complete_algorithm_docs() {
        let catalog = build_default_catalog(None);
        let all = catalog.catalog(None, None);
        assert!(
            all.len() >= 66,
            "expected >= 66 built-in operators (37 BrickKernels + 3 GridKernel2Ds + 26 Tier-2), got {}",
            all.len()
        );
        let mut missing = Vec::new();
        for entry in &all {
            match entry.descriptor.effective_doc() {
                None => missing.push(entry.descriptor.id.as_str().to_string()),
                Some(doc) => {
                    assert!(
                        !doc.overview.trim().is_empty(),
                        "{} has empty AlgorithmDoc.overview",
                        entry.descriptor.id
                    );
                    assert!(
                        !doc.formula.trim().is_empty(),
                        "{} has empty AlgorithmDoc.formula",
                        entry.descriptor.id
                    );
                    assert!(
                        !doc.interpretation_guide.trim().is_empty(),
                        "{} has empty AlgorithmDoc.interpretation_guide",
                        entry.descriptor.id
                    );
                    assert!(
                        !doc.references.is_empty(),
                        "{} has no AlgorithmDoc.references",
                        entry.descriptor.id
                    );
                }
            }
        }
        assert!(
            missing.is_empty(),
            "built-in operators missing AlgorithmDoc entries: {missing:?}"
        );
    }

    #[test]
    fn phase1_and_phase2_kernels_and_horizon_curvature_execute_cleanly() {
        let catalog = build_default_catalog(None);
        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 12,
            n_xl: 12,
            n_z: 32,
            ..Default::default()
        }));
        let reg = VolumeRegistry::new("Synth", VolumeRole::SeismicRaw, "RAM", "test", vol);
        let mut hor = seis_interp::Horizon3D::new("TopSand", 12, 12, [0.2, 0.9, 0.5, 1.0]);
        for il in 1..11 {
            for xl in 1..11 {
                let r2 = ((il as f32 - 6.0).powi(2) + (xl as f32 - 6.0).powi(2)) * 0.1;
                hor.set(il, xl, 12.0 + r2);
            }
        }
        let ws = WorkspaceReadView::from_registry_and_interp(
            &reg,
            vec![hor],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            0,
        );

        let (jm, rx) = JobManager::new();
        let cases: &[(&str, usize)] = &[
            // Phase 1 trace/conditioning BrickKernels
            ("seis.attrib.cosine_phase", 1),
            ("seis.attrib.pseudo_relief", 1),
            ("seis.attrib.phase_rotate", 1),
            ("seis.attrib.weighted_freq_bw", 2),
            ("seis.attrib.thin_bed_indicator", 1),
            ("seis.attrib.agc", 1),
            ("seis.attrib.spectral_whitening", 1),
            // Phase 2 structural/fault BrickKernels
            ("seis.attrib.sof_kuwahara", 1),
            ("seis.attrib.eigen_coherence_c3", 1),
            ("seis.attrib.shape_curvature", 3),
            ("seis.attrib.aberrancy", 2),
            ("seis.attrib.reflector_convergence", 1),
            ("seis.attrib.fault_likelihood", 3),
            ("seis.attrib.fault_enhance", 1),
        ];

        for &(op_id, expected_outs) in cases {
            let op = catalog
                .resolve_operator(op_id, seis_ops::BackendPolicy::AutoFastest)
                .unwrap_or_else(|e| panic!("resolve {op_id}: {e}"));
            let (jid, _) = jm
                .submit_operator(
                    op,
                    OperatorRequest::new(op_id),
                    ws.clone(),
                    OutputStorage::InMemory,
                    JobOrigin::UserUi,
                    None,
                )
                .unwrap_or_else(|e| panic!("submit {op_id}: {e}"));
            loop {
                if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                    && id == jid
                {
                    let delta = result.unwrap_or_else(|e| panic!("{op_id} failed: {e}"));
                    assert_eq!(
                        delta.upsert_volumes.len(),
                        expected_outs,
                        "{op_id} output volume count mismatch"
                    );
                    for (idx, out) in delta.upsert_volumes.iter().enumerate() {
                        let b = out.store.read_brick(out.store.survey().full_sampling());
                        assert!(
                            b.data.iter().all(|v| v.is_finite()),
                            "{op_id} emitted non-finite values in '{}'",
                            out.name
                        );
                        if op_id == "seis.attrib.cosine_phase" {
                            assert!(b.data.iter().all(|&v| (-1.001..=1.001).contains(&v)));
                        } else if op_id == "seis.attrib.eigen_coherence_c3"
                            || (op_id == "seis.attrib.fault_likelihood" && idx == 0)
                        {
                            assert!(b.data.iter().all(|&v| (-0.001..=1.001).contains(&v)));
                        } else if op_id == "seis.attrib.shape_curvature" && idx == 2 {
                            assert!(b.data.iter().all(|&v| (-1.001..=1.001).contains(&v)));
                        }
                    }
                    break;
                }
            }
        }

        // Phase 1 2D Horizon Curvature GridKernel2D — must NOT overwrite horizon Z elevations!
        let curv_op = catalog
            .resolve_operator(
                "seis.surface.horizon_curvature",
                seis_ops::BackendPolicy::AutoFastest,
            )
            .expect("resolve horizon_curvature");
        let (cid, _) = jm
            .submit_operator(
                curv_op,
                OperatorRequest::new("seis.surface.horizon_curvature")
                    .with_params(ParamMap::new().with("metric", ParamValue::Enum("shape_index".into()))),
                ws,
                OutputStorage::InMemory,
                JobOrigin::UserUi,
                None,
            )
            .expect("submit horizon_curvature");
        loop {
            if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                && id == cid
            {
                let delta = result.expect("horizon_curvature succeeded");
                assert!(
                    delta.upsert_horizons.is_empty(),
                    "diagnostic Grid2D curvature must not overwrite horizon elevation grid"
                );
                assert!(
                    delta.report_json["valid_count"].as_u64().unwrap_or(0) > 0,
                    "horizon_curvature report missing valid_count: {}",
                    delta.report_json
                );
                break;
            }
        }
    }

    #[test]
    fn phase3_tier2_operators_execute_cleanly_via_job_manager() {
        let catalog = build_default_catalog(None);
        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 12,
            n_xl: 12,
            n_z: 32,
            ..Default::default()
        }));
        let wells = seis_interp::generate_synthetic_wells(vol.survey());
        let reg = VolumeRegistry::new("Synth", VolumeRole::SeismicRaw, "RAM", "test", vol);
        let mut h1 = seis_interp::Horizon3D::new("TopReservoir", 12, 12, [0.2, 0.9, 0.5, 1.0]);
        let mut h2 = seis_interp::Horizon3D::new("BaseReservoir", 12, 12, [0.9, 0.5, 0.2, 1.0]);
        for il in 0..12 {
            for xl in 0..12 {
                h1.set(il, xl, 10.0 + 0.15 * il as f32);
                h2.set(il, xl, 22.0 + 0.10 * il as f32);
            }
        }
        let ws = WorkspaceReadView::from_registry_and_interp(
            &reg,
            vec![h1, h2],
            Vec::new(),
            Vec::new(),
            wells,
            Vec::new(),
            0,
            0,
        );

        let (jm, rx) = JobManager::new();
        let run_op = |req: OperatorRequest| -> WorkspaceDelta {
            let op = catalog
                .resolve_operator(
                    req.operator_id.as_str(),
                    seis_ops::BackendPolicy::AutoFastest,
                )
                .unwrap_or_else(|e| panic!("resolve {}: {e}", req.operator_id));
            let (jid, _) = jm
                .submit_operator(
                    op,
                    req.clone(),
                    ws.clone(),
                    OutputStorage::InMemory,
                    JobOrigin::UserUi,
                    None,
                )
                .unwrap_or_else(|e| panic!("submit {}: {e}", req.operator_id));
            loop {
                if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                    && id == jid
                {
                    return result.unwrap_or_else(|e| panic!("{} failed: {e}", req.operator_id));
                }
            }
        };

        // 1. Colored Inversion
        let ci = run_op(OperatorRequest::new("seis.attrib.colored_inversion"));
        assert_eq!(ci.upsert_volumes.len(), 1);
        let ci_b = ci.upsert_volumes[0]
            .store
            .read_brick(ci.upsert_volumes[0].store.survey().full_sampling());
        assert!(ci_b.data.iter().all(|v| v.is_finite()));
        assert!(ci.report_json["calibrated_slope_alpha"].is_number());

        // 2. Ant Tracking
        let ant = run_op(
            OperatorRequest::new("seis.detect.ant_tracking").with_params(
                ParamMap::new()
                    .with("n_ants", ParamValue::Int(200))
                    .with("max_steps", ParamValue::Int(20)),
            ),
        );
        assert_eq!(ant.upsert_volumes.len(), 1);
        let ant_b = ant.upsert_volumes[0]
            .store
            .read_brick(ant.upsert_volumes[0].store.survey().full_sampling());
        assert!(ant_b.data.iter().all(|&v| v.is_finite() && (0.0..=1.001).contains(&v)));
        assert!(ant.report_json["accepted_tracks"].is_number());

        // 3. Smooth DTW Well-to-Seismic Tie
        let dtw = run_op(OperatorRequest::new("seis.interp.dtw_well_tie"));
        let r_before = dtw.report_json["unwarped_corr"]
            .as_f64()
            .expect("unwarped_corr");
        let r_after = dtw.report_json["warped_corr"]
            .as_f64()
            .expect("warped_corr");
        assert!(r_before.is_finite() && r_after.is_finite());
        assert!(
            r_after >= r_before - 1e-3,
            "DTW should not materially degrade tie correlation: before={r_before}, after={r_after}"
        );

        // 4. Multi-Attribute PCA
        let pca = run_op(
            OperatorRequest::new("seis.ml.pca")
                .with_params(ParamMap::new().with("n_components", ParamValue::Int(3))),
        );
        assert_eq!(pca.upsert_volumes.len(), 3);
        for v in &pca.upsert_volumes {
            let b = v.store.read_brick(v.store.survey().full_sampling());
            assert!(b.data.iter().all(|x| x.is_finite()));
        }

        // 5. Seismic Facies (both SOM and K-Means++)
        for method in ["som", "kmeans"] {
            let fac = run_op(
                OperatorRequest::new("seis.ml.seismic_facies").with_params(
                    ParamMap::new()
                        .with("method", ParamValue::Enum(method.into()))
                        .with("num_classes", ParamValue::Int(5))
                        .with("iterations", ParamValue::Int(12)),
                ),
            );
            assert_eq!(fac.upsert_volumes.len(), 1);
            let b = fac.upsert_volumes[0]
                .store
                .read_brick(fac.upsert_volumes[0].store.survey().full_sampling());
            assert!(
                b.data
                    .iter()
                    .all(|&v| v.is_finite() && (1.0..=5.001).contains(&v)),
                "facies ({method}) out of range [1..=5]"
            );
        }

        // 6. Multi-Horizon Dip-Integrated Global RGT
        let rgt = run_op(
            OperatorRequest::new("seis.rgt.multi_horizon_rgt")
                .with_params(ParamMap::new().with("iterations", ParamValue::Int(25))),
        );
        assert_eq!(rgt.upsert_volumes.len(), 2);
        assert_eq!(rgt.upsert_volumes[0].role, VolumeRole::Flattened);
        assert_eq!(rgt.upsert_volumes[1].role, VolumeRole::RelativeGeologicTime);
        let rgt_b = rgt.upsert_volumes[1]
            .store
            .read_brick(rgt.upsert_volumes[1].store.survey().full_sampling());
        assert!(rgt_b.data.iter().all(|v| v.is_finite()));
        // Verify strict vertical monotonicity along every trace!
        for il in 0..12 {
            for xl in 0..12 {
                let trc = rgt_b.trace(il, xl);
                for z in 1..trc.len() {
                    assert!(
                        trc[z] > trc[z - 1],
                        "RGT non-monotonic at ({il},{xl},{z}): {} <= {}",
                        trc[z],
                        trc[z - 1]
                    );
                }
            }
        }
        assert!(rgt.report_json["rgt_oracle"].is_object());
    }

    #[test]
    fn phase3_validate_plan_and_multi_tile_sbrk_streaming_parity() {
        let catalog = build_default_catalog(None);
        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 20,
            n_xl: 20,
            n_z: 32,
            ..Default::default()
        }));
        let wells = seis_interp::generate_synthetic_wells(vol.survey());
        let reg = VolumeRegistry::new("Synth", VolumeRole::SeismicRaw, "RAM", "test", vol);
        let ws = WorkspaceReadView::from_registry_and_interp(
            &reg,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            wells,
            Vec::new(),
            0,
            0,
        );

        // 1. Synchronous validate() catches bad Colored Inversion parameters before job submission.
        let ci_op = catalog
            .resolve_operator(
                "seis.attrib.colored_inversion",
                seis_ops::BackendPolicy::AutoFastest,
            )
            .expect("resolve sci");
        let bad_req = OperatorRequest::new("seis.attrib.colored_inversion").with_params(
            ParamMap::new()
                .with("low_hz", ParamValue::Float(50.0))
                .with("high_hz", ParamValue::Float(20.0)),
        );
        assert!(
            ci_op.validate(&bad_req, &ws).is_err(),
            "validate() must reject low_hz >= high_hz synchronously"
        );

        // 2. All 6 Phase-3 operators report non-empty ExecutionPlans with expected streaming flags.
        for (op_id, expect_stream) in [
            ("seis.attrib.colored_inversion", true),
            ("seis.detect.ant_tracking", false),
            ("seis.interp.dtw_well_tie", true),
            ("seis.ml.pca", true),
            ("seis.ml.seismic_facies", true),
            ("seis.rgt.multi_horizon_rgt", true),
        ] {
            let op = catalog
                .resolve_operator(op_id, seis_ops::BackendPolicy::AutoFastest)
                .unwrap();
            let req = OperatorRequest::new(op_id);
            op.validate(&req, &ws)
                .unwrap_or_else(|e| panic!("validate {op_id}: {e}"));
            let plan = op
                .plan(&req, &ws)
                .unwrap_or_else(|e| panic!("plan {op_id}: {e}"));
            assert!(plan.estimated_ram_bytes > 0, "{op_id} RAM estimate must be > 0");
            assert!(!plan.summary.is_empty(), "{op_id} plan summary must be non-empty");
            assert_eq!(
                plan.use_sbrk_streaming, expect_stream,
                "{op_id} streaming flag mismatch"
            );
        }

        // 3. Multi-tile (2x2 = 4 vertical columns at brick_dim=8) out-of-core .sbrk streaming parity
        // vs InMemory single-tile execution for Colored Inversion, PCA, and Seismic Facies!
        let tmp_dir = std::env::temp_dir().join(format!("seis_phase3_stream_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let (jm, rx) = JobManager::new();
        let run_with = |req: OperatorRequest, storage: OutputStorage| -> WorkspaceDelta {
            let op = catalog
                .resolve_operator(
                    req.operator_id.as_str(),
                    seis_ops::BackendPolicy::AutoFastest,
                )
                .unwrap();
            let (jid, _) = jm
                .submit_operator(op, req, ws.clone(), storage, JobOrigin::UserUi, None)
                .unwrap();
            loop {
                if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                    && id == jid
                {
                    return result.expect("operator succeeded");
                }
            }
        };

        let sbrk_storage = OutputStorage::BrickedDir {
            dir: tmp_dir.clone(),
            brick_dim: 16,
        };

        // Colored Inversion: exact bit-close parity between 4-column .sbrk stream and InMemory!
        let sci_mem = run_with(
            OperatorRequest::new("seis.attrib.colored_inversion"),
            OutputStorage::InMemory,
        );
        let sci_sbrk = run_with(
            OperatorRequest::new("seis.attrib.colored_inversion"),
            sbrk_storage.clone(),
        );
        assert_eq!(sci_sbrk.report_json["streamed_columns"].as_u64(), Some(4));
        assert!(sci_sbrk.upsert_volumes[0].sbrk_path.as_ref().is_some_and(|p| p.exists()));
        let b_mem = sci_mem.upsert_volumes[0]
            .store
            .read_brick(sci_mem.upsert_volumes[0].store.survey().full_sampling());
        let b_sbrk = sci_sbrk.upsert_volumes[0]
            .store
            .read_brick(sci_sbrk.upsert_volumes[0].store.survey().full_sampling());
        let max_diff = b_mem
            .data
            .iter()
            .zip(b_sbrk.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "Colored Inversion streamed .sbrk diverged from InMemory: max_diff={max_diff}"
        );

        // Multi-Attribute PCA: 4-column two-pass .sbrk stream produces 3 valid .sbrk cubes matching
        // InMemory explained variance ratios closely (halo-trimmed auto-derived features)!
        let pca_mem = run_with(
            OperatorRequest::new("seis.ml.pca"),
            OutputStorage::InMemory,
        );
        let pca_sbrk = run_with(
            OperatorRequest::new("seis.ml.pca"),
            sbrk_storage.clone(),
        );
        assert_eq!(pca_sbrk.report_json["streamed_columns"].as_u64(), Some(4));
        assert_eq!(pca_sbrk.upsert_volumes.len(), 3);
        let var_mem = pca_mem.report_json["cumulative_variance_pct"].as_f64().unwrap();
        let var_sbrk = pca_sbrk.report_json["cumulative_variance_pct"].as_f64().unwrap();
        assert!(
            (var_mem - var_sbrk).abs() < 1.0,
            "PCA streamed variance diverged: mem={var_mem:.2}% vs sbrk={var_sbrk:.2}%"
        );
        for v in &pca_sbrk.upsert_volumes {
            assert!(v.sbrk_path.as_ref().is_some_and(|p| p.exists()));
            let b = v.store.read_brick(v.store.survey().full_sampling());
            assert!(b.data.iter().all(|x| x.is_finite()));
        }

        // Seismic Facies: 4-column two-pass .sbrk stream classifies all voxels identically in range!
        let fac_sbrk = run_with(
            OperatorRequest::new("seis.ml.seismic_facies").with_params(
                ParamMap::new()
                    .with("method", ParamValue::Enum("som".into()))
                    .with("num_classes", ParamValue::Int(5))
                    .with("iterations", ParamValue::Int(10)),
            ),
            sbrk_storage,
        );
        assert_eq!(fac_sbrk.report_json["streamed_columns"].as_u64(), Some(4));
        assert!(fac_sbrk.upsert_volumes[0].sbrk_path.as_ref().is_some_and(|p| p.exists()));
        let fb = fac_sbrk.upsert_volumes[0]
            .store
            .read_brick(fac_sbrk.upsert_volumes[0].store.survey().full_sampling());
        assert!(fb.data.iter().all(|&v| v.is_finite() && (1.0..=5.001).contains(&v)));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn phase2_full_survey_pipeline_stratigraphy_and_framework_oracle() {
        let catalog = build_default_catalog(None);
        let ops_list = catalog.catalog(None, None);
        assert!(
            ops_list.len() >= 68,
            "expected >= 68 operators including auto_stratigraphy & framework_oracle, got {}",
            ops_list.len()
        );
        // Every operator including the 2 new Phase-2 operators must have complete AlgorithmDoc!
        for op in ops_list {
            let doc = op
                .descriptor
                .effective_doc()
                .unwrap_or_else(|| panic!("missing doc for {}", op.descriptor.id));
            assert!(!doc.formula.is_empty(), "empty formula for {}", op.descriptor.id);
        }

        // Build a salt-free layered synthetic volume with flat + gently dipping beds + hard coal bed
        let survey = seis_core::SurvInfo {
            name: "Phase2Synth".into(),
            inline: seis_core::RangeStep::new(100, 123, 1),
            crossline: seis_core::RangeStep::new(200, 223, 1),
            z: seis_core::ZRange::new(0.0, 4.0, 64),
            z_domain: seis_core::ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut brick = seis_core::VolumeBrick::zeros(24, 24, 64);
        for il in 0..24 {
            for xl in 0..24 {
                for z in 0..64 {
                    let zf = z as f32;
                    let ricker = |dz: f32| -> f32 {
                        let u = dz / 2.2;
                        (1.0 - 2.0 * u * u) * (-(u * u)).exp()
                    };
                    let mut v = 1.0 * ricker(zf - (16.0 + 0.1 * il as f32));
                    v += 1.4 * ricker(zf - (32.0 + 0.08 * xl as f32));
                    v += 1.1 * ricker(zf - (48.0 - 0.08 * il as f32));
                    brick.set(il, xl, z, v);
                }
            }
        }
        let vol: Arc<dyn VolumeStore> = Arc::new(seis_io::InMemoryVolume::new(survey, brick));
        let reg = VolumeRegistry::new("Phase2Synth", VolumeRole::SeismicRaw, "RAM", "test", vol);
        let ws = WorkspaceReadView::from_registry_and_interp(
            &reg,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            0,
        );
        let (jm, rx) = JobManager::new();
        let run_op = |req: OperatorRequest, ws_in: WorkspaceReadView| -> WorkspaceDelta {
            let op = catalog
                .resolve_operator(req.operator_id.as_str(), seis_ops::BackendPolicy::AutoFastest)
                .expect("resolve");
            let (jid, _) = jm
                .submit_operator(op, req, ws_in, OutputStorage::InMemory, JobOrigin::UserUi, None)
                .expect("submit");
            loop {
                if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                    && id == jid
                {
                    return result.expect("op succeeded");
                }
            }
        };

        // 1. Full survey pipeline must automatically interpret horizons (even starting from 0!)
        // AND reject false salt/gas on this salt-free conformable volume!
        let full = run_op(OperatorRequest::new("seis.detect.full_survey_pipeline"), ws.clone());
        assert!(
            full.upsert_horizons.len() >= 2,
            "full_survey_pipeline must auto-track horizons on fresh volume: {}",
            full.report_json
        );
        assert_eq!(
            full.report_json["salt_count"].as_u64(),
            Some(0),
            "salt-free volume must yield 0 salt diapirs: {}",
            full.report_json
        );
        assert_eq!(
            full.report_json["gas_dhi_count"].as_u64(),
            Some(0),
            "hard conformable reflectors must yield 0 false gas DHIs: {}",
            full.report_json
        );
        assert_eq!(
            full.report_json["fault_count"].as_u64(),
            Some(0),
            "unfaulted layered beds must yield 0 false faults: {}",
            full.report_json
        );
        assert_eq!(full.report_json["framework_oracle"]["passed"].as_bool(), Some(true));

        // 2. Standalone Framework Oracle verifies committed horizons cleanly
        let ws2 = WorkspaceReadView::from_registry_and_interp(
            &reg,
            full.upsert_horizons.clone(),
            full.upsert_faults.clone(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            0,
        );
        let fw = run_op(OperatorRequest::new("seis.qc.framework_oracle"), ws2);
        assert_eq!(fw.report_json["passed"].as_bool(), Some(true));
        assert!(fw.report_json["framework_score"].as_f64().unwrap_or(0.0) >= 0.70);
    }

    #[test]
    fn wu_hale_ram_budget_planner_and_sbrk_streaming_cancel_safety() {
        // 1. Small/medium cube must stay 1:1 full resolution.
        let (s_small, g_small, bytes_small) = compute_solver_grid_strides(128, 128, 256, 1024);
        assert_eq!(s_small, [1, 1, 1]);
        assert_eq!(g_small, [128, 128, 256]);
        assert!(bytes_small <= 1024 * 1024 * 1024);

        // 2. Giant 6.3 GB single-cube survey (1024 x 1024 x 1501) MUST fit strictly under 1024 MB cap!
        let (s_big, g_big, bytes_big) = compute_solver_grid_strides(1024, 1024, 1501, 1024);
        assert!(s_big[0] > 1 && s_big[1] > 1 && s_big[2] > 1);
        assert!(
            bytes_big <= 1024 * 1024 * 1024,
            "solver RAM estimate {} exceeded 1024 MB budget (grid {:?}, strides {:?})",
            bytes_big,
            g_big,
            s_big
        );
        assert!(g_big[0] >= 64 && g_big[1] >= 64 && g_big[2] >= 128);

        // 3. Pre-cancelled MultiHorizonRgtOperator must abort cleanly and leave ZERO partial .sbrk files!
        let catalog = build_default_catalog(None);
        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 16,
            n_xl: 16,
            n_z: 24,
            ..Default::default()
        }));
        let reg = VolumeRegistry::new("Synth", VolumeRole::SeismicRaw, "RAM", "test", vol);
        let ws = WorkspaceReadView::from_registry_and_interp(
            &reg,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            0,
        );
        let op = catalog
            .resolve_operator(
                "seis.rgt.multi_horizon_rgt",
                seis_ops::BackendPolicy::AutoFastest,
            )
            .expect("resolve multi_horizon_rgt");
        let dir = std::env::temp_dir().join(format!("seistect_rgt_cancel_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cancel = seis_ops::CancelToken::new();
        cancel.cancel();
        let ctx = seis_ops::ExecContext::new(
            cancel,
            seis_ops::ProgressReporter::default(),
            OutputStorage::BrickedDir {
                dir: dir.clone(),
                brick_dim: 16,
            },
        );
        let res = op.execute(&OperatorRequest::new("seis.rgt.multi_horizon_rgt"), &ws, &ctx);
        assert!(matches!(res, Err(OpError::Cancelled)), "expected Cancelled");
        let leftover = std::fs::read_dir(&dir)
            .map(|rd| rd.count())
            .unwrap_or(0);
        assert_eq!(leftover, 0, "pre-cancelled RGT must leave 0 partial files");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pure_mojo_abi_v3_plugin_full_lifecycle_parity_and_wu_hale_streaming() {
        let so_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../mojo/libseis_mojo_v3.so");
        if !so_path.is_file() {
            // Skip cleanly on CI hosts without a prebuilt Mojo `.so`
            return;
        }

        let catalog = build_default_catalog(None);
        let bundle = match seis_ops::LoadedPlugin::load(&so_path) {
            Ok(b) => b,
            Err(OpError::PluginLoad(msg)) if msg.contains("libKGENCompilerRTShared") => {
                // Skip gracefully when running inside a restricted filesystem sandbox without Modular runtime libs.
                eprintln!("Skipping Mojo runtime test in isolated sandbox: {msg}");
                return;
            }
            Err(e) => panic!("load Pure Mojo ABI v3 .so failed: {e}"),
        };
        assert_eq!(bundle.plugin.abi_version, seis_ops::SEIS_PLUGIN_ABI_V3);
        assert_eq!(bundle.brick_kernels.len(), 6, "6 Mojo 3D BrickKernels expected");
        assert_eq!(bundle.grid_kernels.len(), 1, "1 Mojo 2D GridKernel2D expected");
        assert_eq!(bundle.global_ops.len(), 2, "2 Mojo GlobalVolume ops expected");
        let _pid = catalog.ops.mount_plugin(bundle);

        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 24,
            n_xl: 24,
            n_z: 40,
            ..Default::default()
        }));
        let full_brick = vol.read_brick(vol.survey().full_sampling());

        // 1. Verify Pure Mojo RMS & 5-cube GST Dip parity against RustCpu!
        let rust_rms = catalog
            .ops
            .resolve_brick_kernel(
                "seis.attrib.rms_energy",
                seis_ops::BackendPolicy::Force(seis_ops::BackendKind::RustCpu),
            )
            .expect("rust rms");
        let mojo_rms = catalog
            .ops
            .resolve_brick_kernel(
                "seis.attrib.rms_energy",
                seis_ops::BackendPolicy::Force(seis_ops::BackendKind::MojoCpu),
            )
            .expect("mojo rms");
        let rep_rms = seis_ops::verify_brick_kernel(
            mojo_rms.as_ref(),
            Some(rust_rms.as_ref()),
            &[&full_brick],
            &ParamMap::new().with("half_window", ParamValue::Int(4)),
            vol.survey(),
            1e-4,
        )
        .expect("verify mojo rms");
        assert!(rep_rms.passed, "Mojo RMS parity failed: {rep_rms:?}");

        let rust_gst = catalog
            .ops
            .resolve_brick_kernel(
                "seis.attrib.gst_dip_set",
                seis_ops::BackendPolicy::Force(seis_ops::BackendKind::RustCpu),
            )
            .expect("rust gst");
        let mojo_gst = catalog
            .ops
            .resolve_brick_kernel(
                "seis.attrib.gst_dip_set",
                seis_ops::BackendPolicy::Force(seis_ops::BackendKind::MojoCpu),
            )
            .expect("mojo gst");
        let rep_gst = seis_ops::verify_brick_kernel(
            mojo_gst.as_ref(),
            Some(rust_gst.as_ref()),
            &[&full_brick],
            &ParamMap::new()
                .with("smooth_xy", ParamValue::Int(2))
                .with("smooth_z", ParamValue::Int(3)),
            vol.survey(),
            1e-2,
        )
        .expect("verify mojo gst");
        assert!(rep_gst.passed, "Mojo GST Dip 5-cube parity failed: {rep_gst:?}");

        // 2. Build dipping horizon + fault surface and run streaming Wu & Hale RGT via JobManager
        //    (verifies cross-thread Mojo AsyncRT bootstrap + horizon pin + fault wall + barrier!).
        let mut hor = seis_interp::Horizon3D::new("Dipping Horizon", 24, 24, [1.0, 0.8, 0.2, 1.0]);
        for il in 0..24 {
            for xl in 0..24 {
                hor.z_grid[il * 24 + xl] = 14.0 + 0.15 * il as f32 + 0.1 * xl as f32;
            }
        }
        let mut flt = seis_interp::FaultSurface::new("Test Fault", [1.0, 0.2, 0.2, 1.0]);
        flt.sticks.push(seis_interp::FaultStick {
            points: vec![[12.0, 4.0, 6.0], [12.0, 4.0, 34.0]],
        });
        flt.sticks.push(seis_interp::FaultStick {
            points: vec![[12.0, 20.0, 6.0], [12.0, 20.0, 34.0]],
        });

        let reg = VolumeRegistry::new("Synth", VolumeRole::SeismicRaw, "RAM", "test", vol);
        let ws = WorkspaceReadView::from_registry_and_interp(
            &reg,
            vec![hor],
            vec![flt],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            0,
        );
        let (jm, rx) = JobManager::new();
        let out_dir =
            std::env::temp_dir().join(format!("seistect_mojo_rgt_sbrk_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out_dir);

        for (method, use_bar) in [("hale_wu2015", false), ("wu2022_iterative", true)] {
            let op = catalog
                .resolve_operator(
                    "seis.rgt.multi_horizon_rgt",
                    seis_ops::BackendPolicy::PreferMojo,
                )
                .expect("resolve multi_horizon_rgt");
            let req = OperatorRequest::new("seis.rgt.multi_horizon_rgt")
                .with_params(
                    ParamMap::new()
                        .with("method", ParamValue::Enum(method.into()))
                        .with("smooth_iterations", ParamValue::Int(30))
                        .with("wu_passes", ParamValue::Int(2))
                        .with("use_active_horizon_barrier", ParamValue::Bool(use_bar))
                        .with("max_solver_ram_mb", ParamValue::Int(256)),
                )
                .with_backend_policy(seis_ops::BackendPolicy::PreferMojo);
            let plan = op.plan(&req, &ws).expect("plan");
            assert!(plan.use_sbrk_streaming);
            let (jid, _) = jm
                .submit_operator(
                    op,
                    req,
                    ws.clone(),
                    OutputStorage::BrickedDir {
                        dir: out_dir.join(method),
                        brick_dim: 16,
                    },
                    JobOrigin::UserUi,
                    None,
                )
                .expect("submit wu_hale");
            let delta = loop {
                if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                    && id == jid
                {
                    break result.expect("mojo wu_hale execute via JobManager");
                }
            };
            assert_eq!(delta.upsert_volumes.len(), 2);
            assert_eq!(delta.report_json["using_mojo_solver"].as_bool(), Some(true));
            assert_eq!(delta.report_json["using_mojo_slopes"].as_bool(), Some(true));
            assert_eq!(delta.report_json["using_mojo_resampler"].as_bool(), Some(true));
            let oracle = delta.rgt_oracle.as_ref().expect("rgt oracle");
            assert!(
                oracle.monotonicity_violation_pct < 0.01,
                "Mojo Wu & Hale ({method}) must have 0% monotonicity violations: {oracle:?}"
            );
            let rgt_b = delta.upsert_volumes[1]
                .store
                .read_brick(delta.upsert_volumes[1].store.survey().full_sampling());
            assert!(rgt_b.data.iter().all(|v| v.is_finite()));
            for il in 0..24 {
                for xl in 0..24 {
                    let tr = rgt_b.trace(il, xl);
                    for z in 1..tr.len() {
                        assert!(tr[z] > tr[z - 1], "non-monotonic at ({il},{xl},{z})");
                    }
                }
            }
        }

        // 3. Also verify standalone `mojo.rgt.native_flatten` AND `seis.surface.fault_smooth` on worker threads!
        let nf_op = catalog
            .resolve_operator("mojo.rgt.native_flatten", seis_ops::BackendPolicy::PreferMojo)
            .expect("resolve mojo.rgt.native_flatten");
        let (nf_id, _) = jm
            .submit_operator(
                nf_op,
                OperatorRequest::new("mojo.rgt.native_flatten")
                    .with_params(ParamMap::new().with("cg_iters", ParamValue::Int(20))),
                ws.clone(),
                OutputStorage::InMemory,
                JobOrigin::UserUi,
                None,
            )
            .expect("submit native_flatten");
        loop {
            if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                && id == nf_id
            {
                let d = result.expect("mojo.rgt.native_flatten ok");
                assert_eq!(d.upsert_volumes.len(), 2);
                break;
            }
        }

        let sm_op = catalog
            .resolve_operator(
                "seis.surface.fault_smooth",
                seis_ops::BackendPolicy::Force(seis_ops::BackendKind::MojoCpu),
            )
            .expect("resolve mojo surface smooth");
        let (sm_id, _) = jm
            .submit_operator(
                sm_op,
                OperatorRequest::new("seis.surface.fault_smooth")
                    .with_params(ParamMap::new().with("passes", ParamValue::Int(2))),
                ws,
                OutputStorage::InMemory,
                JobOrigin::UserUi,
                None,
            )
            .expect("submit mojo surface smooth");
        loop {
            if let JobEvent::Finished { id, result, .. } = rx.recv_blocking().unwrap()
                && id == sm_id
            {
                let d = result.expect("mojo surface smooth ok");
                assert_eq!(d.upsert_horizons.len(), 1);
                break;
            }
        }

        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn wu_hale_flatten_unflatten_roundtrip_and_multi_methodology_pairing() {
        use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};
        use seis_interp::Horizon3D;
        use seis_io::{InMemoryVolume, VolumeRegistry, VolumeRole};
        use seis_ops::{BackendPolicy, ExecContext, ParamMap, ParamValue};

        // Synthetic dipping reflectors with realistic physical Z axis (z_start = 400 ms, dt = 4 ms)
        let (n_il, n_xl, n_z) = (18usize, 18usize, 48usize);
        let survey = SurvInfo {
            name: "DippingRoundTrip".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange {
                start: 400.0,
                step: 4.0,
                count: n_z,
            },
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut raw_brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut hor = Horizon3D::new("TopTarget", n_il, n_xl, [1.0, 0.8, 0.2, 1.0]);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let shift = 0.25 * (il as f32 - 8.5) + 0.18 * (xl as f32 - 8.5);
                hor.set(il, xl, 24.0 + shift);
                let tr = raw_brick.trace_mut(il, xl);
                for z in 0..n_z {
                    let phase = (z as f32 - shift) * 0.45;
                    tr[z] = phase.sin() + 0.4 * (phase * 1.9).cos();
                }
            }
        }
        let raw_arc: Arc<dyn seis_io::VolumeStore> =
            Arc::new(InMemoryVolume::new(survey.clone(), raw_brick.clone()));
        let mut reg = VolumeRegistry::new(
            "Dipping Raw",
            VolumeRole::SeismicRaw,
            "RAM",
            "synthetic",
            raw_arc,
        );

        let catalog = build_default_catalog(None);
        let ctx = ExecContext::default();
        let snap = |r: &VolumeRegistry| {
            WorkspaceReadView::from_registry_and_interp(
                r,
                vec![hor.clone()],
                vec![],
                vec![],
                vec![],
                vec![],
                0,
                0,
            )
        };

        // 1. Register a Single-Horizon Surface Flattening pair FIRST (physical-Z RGT!)
        let surf_op = catalog
            .resolve_operator("seis.rgt.build_horizon_rgt", BackendPolicy::AutoFastest)
            .expect("resolve build_horizon_rgt");
        let surf_delta = surf_op
            .execute(
                &OperatorRequest::new("seis.rgt.build_horizon_rgt")
                    .with_params(ParamMap::new().with("horizon_name", ParamValue::String("TopTarget".into()))),
                &snap(&reg),
                &ctx,
            )
            .expect("surface flattening succeeds");
        for out in surf_delta.upsert_volumes {
            reg.upsert(out.name, out.role, out.storage_label, out.provenance, out.store);
        }

        // 2. Register Wu & Hale Global Flattening pair SECOND (sample-index RGT!)
        let wh_op = catalog
            .resolve_operator("seis.rgt.multi_horizon_rgt", BackendPolicy::AutoFastest)
            .expect("resolve multi_horizon_rgt");
        let wh_delta = wh_op
            .execute(
                &OperatorRequest::new("seis.rgt.multi_horizon_rgt").with_params(
                    ParamMap::new()
                        .with("smooth_iterations", ParamValue::Int(24))
                        .with("horizon_weight", ParamValue::Float(0.75)),
                ),
                &snap(&reg),
                &ctx,
            )
            .expect("wu & hale flattening succeeds");
        let mut wh_flat_id = None;
        let mut wh_rgt_id = None;
        for out in wh_delta.upsert_volumes {
            let role = out.role;
            let id = reg.upsert(out.name, role, out.storage_label, out.provenance, out.store);
            if role == VolumeRole::Flattened {
                wh_flat_id = Some(id);
            } else if role == VolumeRole::RelativeGeologicTime {
                wh_rgt_id = Some(id);
            }
        }
        let wh_flat_id = wh_flat_id.expect("wu & hale flattened registered");
        let wh_rgt_id = wh_rgt_id.expect("wu & hale rgt registered");

        // 3. Activate the Wu & Hale Flattened volume and run `seis.rgt.unflatten_volume`
        //    WITHOUT explicitly passing `rgt` — must auto-pair Wu & Hale RGT (NOT Surface RGT!)
        assert!(reg.set_active(wh_flat_id));
        let unflat_op = catalog
            .resolve_operator("seis.rgt.unflatten_volume", BackendPolicy::AutoFastest)
            .expect("resolve unflatten_volume");
        let unflat_delta = unflat_op
            .execute(
                &OperatorRequest::new("seis.rgt.unflatten_volume"),
                &snap(&reg),
                &ctx,
            )
            .expect("unflatten wu & hale volume succeeds");

        assert_eq!(
            unflat_delta.report_json["rgt_volume_id"].as_u64(),
            Some(wh_rgt_id.0 as u64),
            "must pair Wu & Hale Flattened with Wu & Hale RGT, NOT earlier Surface RGT!"
        );
        assert_eq!(
            unflat_delta.report_json["rgt_units_mode"].as_str(),
            Some("sample_index"),
            "Wu & Hale RGT must be detected as sample_index even with z_start=400, dt=4"
        );

        // Verify high round-trip fidelity (flatten -> unflatten reconstructs original dipping seismic!)
        let unflat_brick = unflat_delta.upsert_volumes[0]
            .store
            .read_brick(survey.full_sampling());
        let (mut num, mut den_a, mut den_b) = (0.0f64, 0.0f64, 0.0f64);
        for il in 3..(n_il - 3) {
            for xl in 3..(n_xl - 3) {
                for z in 8..(n_z - 8) {
                    let a = raw_brick.get(il, xl, z) as f64;
                    let b = unflat_brick.get(il, xl, z) as f64;
                    num += a * b;
                    den_a += a * a;
                    den_b += b * b;
                }
            }
        }
        let corr = num / (den_a.sqrt() * den_b.sqrt()).max(1e-12);
        assert!(
            corr > 0.94,
            "Wu & Hale flatten -> unflatten round-trip correlation too low: {corr:.4}"
        );

        // 4. Verify calling `seis.rgt.unflatten_volume` while SeismicRaw is active targets the
        //    latest Flattened volume (Wu & Hale) instead of double-warping raw seismic!
        assert!(reg.set_active(seis_io::VolumeId(0)));
        let auto_delta = unflat_op
            .execute(
                &OperatorRequest::new("seis.rgt.unflatten_volume"),
                &snap(&reg),
                &ctx,
            )
            .expect("unflatten when raw is active auto-targets latest flattened");
        assert_eq!(
            auto_delta.report_json["input_volume_id"].as_u64(),
            Some(wh_flat_id.0 as u64)
        );
        assert_eq!(
            auto_delta.report_json["rgt_volume_id"].as_u64(),
            Some(wh_rgt_id.0 as u64)
        );
    }

    #[test]
    fn whole_volume_pipeline_scopes_attributes_channels_and_well_ties() {
        let catalog = build_default_catalog(None);
        let survey = seis_core::SurvInfo {
            name: "ChannelWellSynth".into(),
            inline: seis_core::RangeStep::new(100, 131, 1),
            crossline: seis_core::RangeStep::new(200, 231, 1),
            z: seis_core::ZRange::new(400.0, 4.0, 48),
            z_domain: seis_core::ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut brick = seis_core::VolumeBrick::zeros(32, 32, 48);
        for il in 0..32 {
            for xl in 0..32 {
                let xl_ch = 16.0 + 4.5 * ((il as f32 - 3.0) * 0.24).sin();
                for z in 0..48 {
                    let zf = z as f32;
                    let ricker = |dz: f32| -> f32 {
                        let u = dz / 2.2;
                        (1.0 - 2.0 * u * u) * (-(u * u)).exp()
                    };
                    let mut v = 0.85 * ricker(zf - 12.0) + 0.9 * ricker(zf - 36.0);
                    // Carve a strong low-frequency meandering channel sand at Z = 23..26 across IL 3..29
                    if (3..29).contains(&il) && (xl as f32 - xl_ch).abs() <= 1.7 {
                        let u = (zf - 24.5) / 2.8;
                        v += -3.8 * (1.0 - 2.0 * u * u) * (-(u * u)).exp();
                    }
                    brick.set(il, xl, z, v);
                }
            }
        }
        let vol: Arc<dyn VolumeStore> = Arc::new(seis_io::InMemoryVolume::new(survey.clone(), brick));
        let reg = VolumeRegistry::new("ChannelWellSynth", VolumeRole::SeismicRaw, "RAM", "test", vol);
        let well = seis_interp::WellBore {
            name: "EXP-1".into(),
            color: [0.2, 0.9, 0.4, 1.0],
            visible: true,
            trajectory: (0..48).map(|z| [16.0, 16.0, z as f32]).collect(),
            z_values: (0..48).map(|z| 400.0 + z as f32 * 4.0).collect(),
            logs: Vec::new(),
            markers: vec![
                seis_interp::WellMarker {
                    name: "Top Marker".into(),
                    z_value: 400.0 + 12.0 * 4.0,
                    color: [1.0, 0.8, 0.2, 1.0],
                },
                seis_interp::WellMarker {
                    name: "Base Marker".into(),
                    z_value: 400.0 + 36.0 * 4.0,
                    color: [0.3, 0.9, 0.7, 1.0],
                },
            ],
        };
        let ws = WorkspaceReadView::from_registry_and_interp(
            &reg,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![well],
            Vec::new(),
            0,
            0,
        );
        let ctx = seis_ops::ExecContext::default();

        // 1. Standalone `seis.detect.extract_channels` extracts the meandering channel & saves Sweetness
        let ch_op = catalog
            .resolve_operator("seis.detect.extract_channels", seis_ops::BackendPolicy::AutoFastest)
            .expect("resolve extract_channels");
        let ch_delta = ch_op
            .execute(&OperatorRequest::new("seis.detect.extract_channels"), &ws, &ctx)
            .expect("extract_channels succeeds");
        assert!(
            ch_delta.report_json["channel_count"].as_u64().unwrap_or(0) >= 1,
            "expected >=1 channel extracted: {}",
            ch_delta.report_json
        );
        assert!(
            ch_delta.upsert_volumes.iter().any(|v| v.name == "Sweetness"),
            "extract_channels should persist Sweetness volume"
        );

        // 2. Scoped `seis.detect.full_survey_pipeline` with channels-only skips surfaces & faults
        let full_op = catalog
            .resolve_operator("seis.detect.full_survey_pipeline", seis_ops::BackendPolicy::AutoFastest)
            .expect("resolve full_survey_pipeline");
        let scoped_params = ParamMap::new()
            .with("include_attributes", ParamValue::Bool(true))
            .with("include_surfaces", ParamValue::Bool(false))
            .with("include_faults", ParamValue::Bool(false))
            .with("include_channels", ParamValue::Bool(true))
            .with("include_salt_dhi", ParamValue::Bool(false))
            .with("include_closures", ParamValue::Bool(false));
        let scoped = full_op
            .execute(
                &OperatorRequest::new("seis.detect.full_survey_pipeline").with_params(scoped_params),
                &ws,
                &ctx,
            )
            .expect("scoped channels-only pipeline succeeds");
        assert_eq!(scoped.upsert_horizons.len(), 0);
        assert_eq!(scoped.upsert_faults.len(), 0);
        assert!(
            scoped.report_json["channel_count"].as_u64().unwrap_or(0) >= 1,
            "scoped channels run must detect channel: {}",
            scoped.report_json
        );

        // 3. Full whole-volume run computes attributes + horizons + channels + auto well-top ties!
        let full = full_op
            .execute(&OperatorRequest::new("seis.detect.full_survey_pipeline"), &ws, &ctx)
            .expect("full whole-volume pipeline succeeds");
        assert!(
            full.upsert_volumes.len() >= 5,
            "whole-volume pipeline should persist GST + Sweetness + Curvature + FaultLikelihood attrs"
        );
        assert!(full.upsert_horizons.len() >= 1);
        assert!(full.report_json["channel_count"].as_u64().unwrap_or(0) >= 1);
        assert!(
            full.report_json["well_tie_count"].as_u64().unwrap_or(0) >= 1,
            "expected auto well-top tie with EXP-1 markers: {}",
            full.report_json
        );
    }

    #[test]
    fn bounded_memory_streaming_helpers_preserve_accuracy_and_voxel_budgets() {
        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 24,
            n_xl: 20,
            n_z: 32,
            ..Default::default()
        }));
        let survey = vol.survey().clone();
        let full_brick = vol.read_brick(seis_core::TrcKeyZSampling::full(&survey));
        let ctx = seis_ops::ExecContext::default();

        // 1. Single-inline streaming read_recon_volume respects max_voxels and matches full brick
        //    (with 3-tap binomial anti-aliasing when s_z >= 2)
        let recon = read_recon_volume(vol.as_ref(), &survey, 2_000, &ctx).expect("recon ok");
        assert!(recon.brick.data.len() <= 2_000);
        assert!(recon.strides[0] >= 1 && recon.strides[1] >= 1 && recon.strides[2] >= 1);
        for ri in 0..recon.survey.n_il() {
            for rx in 0..recon.survey.n_xl() {
                for rz in 0..recon.survey.n_z() {
                    let si = ri * recon.strides[0];
                    let sx = rx * recon.strides[1];
                    let sz = rz * recon.strides[2];
                    let expected = if recon.strides[2] >= 2 {
                        let zm = sz.saturating_sub(1);
                        let zp = (sz + 1).min(survey.n_z() - 1);
                        0.25 * full_brick.get(si, sx, zm)
                            + 0.50 * full_brick.get(si, sx, sz)
                            + 0.25 * full_brick.get(si, sx, zp)
                    } else {
                        full_brick.get(si, sx, sz)
                    };
                    let got = recon.brick.get(ri, rx, rz);
                    assert!(
                        (expected - got).abs() < 1e-6,
                        "recon mismatch at ({ri},{rx},{rz}): {expected} vs {got}"
                    );
                }
            }
        }

        // 2. read_recon_volume_full_z preserves 100% native Z sampling (strides[2] == 1) bit-for-bit
        let recon_z =
            read_recon_volume_full_z(vol.as_ref(), &survey, 2_000, &ctx).expect("recon_z ok");
        assert_eq!(recon_z.strides[2], 1);
        assert_eq!(recon_z.survey.n_z(), survey.n_z());
        assert!(recon_z.brick.data.len() <= 2_000);
        for ri in 0..recon_z.survey.n_il() {
            for rx in 0..recon_z.survey.n_xl() {
                for rz in 0..recon_z.survey.n_z() {
                    let expected =
                        full_brick.get(ri * recon_z.strides[0], rx * recon_z.strides[1], rz);
                    let got = recon_z.brick.get(ri, rx, rz);
                    assert!(
                        (expected - got).abs() < 1e-6,
                        "recon_z mismatch at ({ri},{rx},{rz}): {expected} vs {got}"
                    );
                }
            }
        }

        // 3. read_well_local_brick extracts exact local sub-brick around wellbore trajectory
        let well = seis_interp::WellBore {
            name: "TEST-W1".into(),
            color: [1.0, 0.8, 0.2, 1.0],
            visible: true,
            trajectory: vec![
                [10.0, 8.0, 0.0],
                [12.0, 9.0, (survey.n_z() - 1) as f32],
            ],
            z_values: vec![
                survey.z.start,
                survey.z.start + (survey.n_z() - 1) as f32 * survey.z.step,
            ],
            logs: Vec::new(),
            markers: Vec::new(),
        };
        let (local_brick, local_survey, local_well) =
            read_well_local_brick(vol.as_ref(), &survey, &well);
        assert_eq!(local_survey.n_z(), survey.n_z());
        let wi = local_well.trajectory[0][0].round() as usize;
        let wx = local_well.trajectory[0][1].round() as usize;
        assert!(
            (local_brick.get(wi, wx, 10) - full_brick.get(10, 8, 10)).abs() < 1e-6,
            "local well brick must be bit-exact"
        );

        // 4. Streaming horizon attribute extraction matches in-memory extract_horizon_attribute bit-for-bit
        let mut hor = seis_interp::Horizon3D::new("H_Test", 24, 20, [0.2, 0.9, 0.5, 1.0]);
        for il in 1..23 {
            for xl in 1..19 {
                hor.set(il, xl, 12.25 + 0.1 * (il as f32) - 0.05 * (xl as f32));
            }
        }
        for mode in [
            seis_interp::HorizonAttrMode::Amplitude,
            seis_interp::HorizonAttrMode::RmsWindow { half_window: 3 },
            seis_interp::HorizonAttrMode::MaxAbsWindow { half_window: 2 },
            seis_interp::HorizonAttrMode::MeanPositive { half_window: 3 },
            seis_interp::HorizonAttrMode::MaxPositive { half_window: 2 },
            seis_interp::HorizonAttrMode::MinNegative { half_window: 2 },
            seis_interp::HorizonAttrMode::ReflectionIntensity {
                half_window: 2,
                dt_ms_x10: 40,
            },
        ] {
            let ref_map = seis_interp::extract_horizon_attribute(&full_brick, &hor, mode);
            let stream_map =
                extract_horizon_attribute_streaming_store(vol.as_ref(), &survey, &hor, mode, &ctx)
                    .expect("streaming horizon attribute ok");
            assert_eq!(ref_map.valid_count, stream_map.valid_count);
            for (a, b) in ref_map.values.iter().zip(stream_map.values.iter()) {
                if a.is_nan() {
                    assert!(b.is_nan());
                } else {
                    assert!((a - b).abs() < 1e-5, "mode {mode:?} mismatch: {a} vs {b}");
                }
            }
        }
    }
}
