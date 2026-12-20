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
    ExtractFaultSurfacesOperator, ExtractGeobodiesOperator, FrequencyForwardModelOperator,
    FullSurveyAutoPipelineOperator, HorizonAttributeMapOperator, HorizonIsopachOperator,
    MakeHorizonSurfaceOperator, SpectrumQcOperator, StructureScanOperator,
    VerifyHorizonOracleOperator, VerifyRgtOracleOperator, VerifyWellTieOracleOperator,
    register_extra_operators,
};
pub use job_manager::{JobEvent, JobId, JobManager, JobOrigin, JobRecord, JobStatus};
pub use operator::{
    ExecutionPlan, InputBinding, Operator, OperatorRequest, RegistryBrickOperator,
    RegistryGlobalPluginOperator, RegistryGridOperator, RuntimeCatalog,
};
pub use phase3_ops::{
    AntTrackingOperator, ColoredInversionOperator, DtwWellTieOperator, MultiAttribPcaOperator,
    MultiHorizonRgtOperator, SeismicFaciesOperator, register_phase3_operators,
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
            ("seis.rgt.multi_horizon_rgt", false),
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
}
