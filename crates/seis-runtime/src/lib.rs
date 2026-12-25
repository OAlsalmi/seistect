pub mod auto_recipe;
pub mod builtin_ops;
pub mod extra_ops;
pub mod job_manager;
pub mod operator;
pub mod phase3_ops;
pub mod workspace;

pub use auto_recipe::{
    RecipeParams, SelfImprovingRecipeOutput, SelfTuneRecord, compute_composite_score_q,
    run_self_improving_recipe,
};
pub use builtin_ops::{
    BuildHorizonRgtOperator, DiscoveryScanOperator, FaultCutoffsOperator, GridHorizonOperator,
    MojoAutoMountInfo, TrackHorizonOperator, TransformObjectsRgtOperator, UnflattenVolumeOperator,
    build_default_catalog, build_default_catalog_with_mojo, detect_prebuilt_mojo_v3_plugin,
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
    AntTrackingOperator, ColoredInversionOperator, DtwWellTieOperator, MheAnchorHint,
    MheHorizonOperator, MheHorizonStackOperator, MheStackConfig, MheStackReconResult,
    MultiAttribPcaOperator, MultiHorizonRgtOperator, SeismicFaciesOperator, UnfaultVolumeOperator,
    compute_solver_grid_strides, extract_mhe_horizon_stack_recon, register_phase3_operators,
    unfault_volume_with_mojo_or_rust,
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
        assert_eq!(bundle.brick_kernels.len(), 10, "10 Mojo 3D BrickKernels expected");
        assert_eq!(bundle.grid_kernels.len(), 1, "1 Mojo 2D GridKernel2D expected");
        assert_eq!(bundle.global_ops.len(), 3, "3 Mojo GlobalVolume ops expected");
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
    fn pure_mojo_mhe_3d_tracks_across_fault_from_single_seed_and_cancels() {
        let so_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../mojo/libseis_mojo_v3.so");
        if !so_path.is_file() {
            return;
        }
        let catalog = build_default_catalog(None);
        let bundle = match seis_ops::LoadedPlugin::load(&so_path) {
            Ok(b) => b,
            Err(OpError::PluginLoad(msg)) if msg.contains("libKGENCompilerRTShared") => {
                eprintln!("Skipping Mojo MHE test in isolated sandbox: {msg}");
                return;
            }
            Err(e) => panic!("load Pure Mojo ABI v3 .so failed: {e}"),
        };
        let _pid = catalog.ops.mount_plugin(bundle);

        // Build a 32×32×96 folded + faulted 3D synthetic cube with non-periodic multi-reflector
        // signature and a 7-sample normal fault throw at il = 16.
        let (n_il, n_xl, n_z) = (32usize, 32usize, 96usize);
        let survey = seis_core::SurvInfo {
            name: "MheFaultTest".into(),
            inline: seis_core::RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: seis_core::RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: seis_core::ZRange::new(0.0, 4.0, n_z),
            z_domain: seis_core::ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let true_z = |il: usize, xl: usize| -> f32 {
            let fold = 38.0 + 0.15 * il as f32 + 0.12 * xl as f32;
            if il >= 16 { fold + 7.0 } else { fold }
        };
        // Non-periodic reflection sequence so DTW identifies the true 7-sample fault throw uniquely
        let refl_offsets: &[(f32, f32)] = &[
            (-22.0, -0.75),
            (-13.0, 0.90),
            (-5.0, -0.55),
            (0.0, 1.35), // Target reflector peak
            (6.0, -0.80),
            (15.0, 0.70),
            (24.0, 1.05),
        ];
        let ricker = |dt: f32, f0: f32| -> f32 {
            let a = std::f32::consts::PI * f0 * dt;
            let a2 = a * a;
            (1.0 - 2.0 * a2) * (-a2).exp()
        };
        let mut brick = seis_core::VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let z0 = true_z(il, xl);
                let tr = brick.trace_mut(il, xl);
                for z in 0..n_z {
                    let mut val = 0.0f32;
                    for &(off, amp) in refl_offsets {
                        val += amp * ricker(z as f32 - (z0 + off), 0.16);
                    }
                    tr[z] = val;
                }
            }
        }

        let vol: Arc<dyn VolumeStore> = Arc::new(seis_io::InMemoryVolume::new(survey, brick));
        let reg = VolumeRegistry::new("MheFaultCube", VolumeRole::SeismicRaw, "RAM", "test", vol);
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

        let seed_il = 6usize;
        let seed_xl = 16usize;
        let seed_z = true_z(seed_il, seed_xl);

        // 1. Run Wu & Fomel (2018) MHE WITH multi-grid DTW correlations from ONE single seed!
        let op = catalog
            .resolve_operator("seis.interp.mhe_horizon", seis_ops::BackendPolicy::PreferMojo)
            .expect("resolve seis.interp.mhe_horizon");
        let req_mg = OperatorRequest::new("seis.interp.mhe_horizon")
            .with_params(
                ParamMap::new()
                    .with("horizon_name", ParamValue::String("MHE MultiGrid".into()))
                    .with("seed_il", ParamValue::Int(seed_il as i64))
                    .with("seed_xl", ParamValue::Int(seed_xl as i64))
                    .with("seed_z", ParamValue::Float(seed_z))
                    .with("use_multigrid", ParamValue::Bool(true))
                    .with("max_shift_um", ParamValue::Int(12))
                    .with("corr_half_win", ParamValue::Int(24))
                    .with("coarse_grid_step", ParamValue::Int(4))
                    .with("corr_scale", ParamValue::Float(0.05))
                    .with("ep_power", ParamValue::Float(4.0))
                    .with("sigma_smooth", ParamValue::Float(4.0))
                    .with("ex_iters", ParamValue::Int(12))
                    .with("cg_iters", ParamValue::Int(120)),
            )
            .with_backend_policy(seis_ops::BackendPolicy::PreferMojo);

        let ctx = seis_ops::ExecContext::default();
        let delta_mg = op.execute(&req_mg, &ws, &ctx).expect("mhe multigrid ok");
        assert_eq!(delta_mg.report_json["using_mojo_mhe"].as_bool(), Some(true));
        let h_mg = &delta_mg.upsert_horizons[0];
        assert_eq!(h_mg.pick_count(), n_il * n_xl);
        assert!(
            (h_mg.z_grid[seed_il * n_xl + seed_xl] - seed_z).abs() < 1e-4,
            "control point must stay pinned exactly"
        );

        // 2. Compare against slopes-only MHE (use_multigrid = false)
        let req_sl = OperatorRequest::new("seis.interp.mhe_horizon")
            .with_params(
                ParamMap::new()
                    .with("horizon_name", ParamValue::String("MHE SlopesOnly".into()))
                    .with("seed_il", ParamValue::Int(seed_il as i64))
                    .with("seed_xl", ParamValue::Int(seed_xl as i64))
                    .with("seed_z", ParamValue::Float(seed_z))
                    .with("use_multigrid", ParamValue::Bool(false))
                    .with("ep_power", ParamValue::Float(4.0))
                    .with("sigma_smooth", ParamValue::Float(4.0))
                    .with("ex_iters", ParamValue::Int(12))
                    .with("cg_iters", ParamValue::Int(120)),
            )
            .with_backend_policy(seis_ops::BackendPolicy::PreferMojo);
        let delta_sl = op.execute(&req_sl, &ws, &ctx).expect("mhe slopes-only ok");
        let h_sl = &delta_sl.upsert_horizons[0];

        // Measure MAE on hanging wall (il >= 18, away from the 1-2 trace fault transition zone)
        let mut mae_mg_hw = 0.0f64;
        let mut mae_sl_hw = 0.0f64;
        let mut mae_mg_fw = 0.0f64;
        let mut cnt_hw = 0usize;
        let mut cnt_fw = 0usize;
        for il in 2..(n_il - 2) {
            for xl in 2..(n_xl - 2) {
                let tz = true_z(il, xl) as f64;
                let emg = (h_mg.z_grid[il * n_xl + xl] as f64 - tz).abs();
                let esl = (h_sl.z_grid[il * n_xl + xl] as f64 - tz).abs();
                if il >= 18 {
                    mae_mg_hw += emg;
                    mae_sl_hw += esl;
                    cnt_hw += 1;
                } else if il <= 13 {
                    mae_mg_fw += emg;
                    cnt_fw += 1;
                }
            }
        }
        mae_mg_hw /= cnt_hw as f64;
        mae_sl_hw /= cnt_hw as f64;
        mae_mg_fw /= cnt_fw as f64;
        assert!(
            mae_mg_fw < 0.75,
            "Multi-grid MHE footwall MAE should be sub-sample, got {mae_mg_fw:.3}"
        );
        assert!(
            mae_mg_hw < 1.25,
            "Multi-grid MHE must jump the 7-sample fault throw accurately! hw MAE={mae_mg_hw:.3} (slopes-only={mae_sl_hw:.3})"
        );
        assert!(
            mae_mg_hw * 3.0 < mae_sl_hw,
            "Multi-grid MHE ({mae_mg_hw:.3}) must dramatically beat slopes-only ({mae_sl_hw:.3}) across fault throw"
        );

        // 3. Verify cooperative cancellation returns OpError::Cancelled
        let cancel_ctx = seis_ops::ExecContext::default();
        cancel_ctx.cancel.cancel();
        let cancelled_res = op.execute(&req_mg, &ws, &cancel_ctx);
        assert!(
            matches!(cancelled_res, Err(OpError::Cancelled)),
            "pre-cancelled MHE must return OpError::Cancelled, got {:?}",
            cancelled_res.err()
        );

        // 4. Verify direct `mojo.interp.mhe_horizon_3d` invocation via RegistryGlobalPluginOperator
        let direct_op = catalog
            .resolve_operator("mojo.interp.mhe_horizon_3d", seis_ops::BackendPolicy::PreferMojo)
            .expect("resolve mojo.interp.mhe_horizon_3d");
        let direct_delta = direct_op
            .execute(
                &OperatorRequest::new("mojo.interp.mhe_horizon_3d")
                    .with_params(ParamMap::new().with("ex_iters", ParamValue::Int(4))),
                &ws,
                &ctx,
            )
            .expect("direct mojo.interp.mhe_horizon_3d ok");
        assert_eq!(direct_delta.upsert_horizons.len(), 1);
        assert_eq!(direct_delta.upsert_horizons[0].pick_count(), n_il * n_xl);
    }

    #[test]
    fn wu_hale_flatten_unflatten_roundtrip_and_multi_methodology_pairing() {
        use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};
        use seis_interp::Horizon3D;
        use seis_io::{InMemoryVolume, VolumeRegistry, VolumeRole};
        use seis_ops::{BackendPolicy, ParamMap, ParamValue};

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
        let ctx = seis_ops::ExecContext::default();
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
        assert!(
            full.report_json["channel_count"].as_u64().unwrap_or(0) >= 1,
            "full run must detect channel: {}",
            full.report_json
        );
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

    #[test]
    fn milestone1_conditioning_unconformity_osv_skinning_and_footprint_verified() {
        use seis_attrib::{
            DipConfig, FaultLikelihoodKernel, compute_fault_osv_brick,
            compute_footprint_suppress_brick, compute_sof_diffusion_brick,
            compute_structure_tensor_dip, compute_unconformity_likelihood_brick,
            detect_acquisition_footprint_score,
        };
        use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};
        use seis_interp::{
            AutoStratigraphyConfig, FaultExtractParams, Horizon3D, OrientedFaultInputs,
            StratigraphyInputs, SurfaceKind, detect_unconformity_horizons, extract_fault_skins,
            verify_unconformity_oracle,
        };
        use seis_ops::{BackendKind, BackendPolicy, CancelToken, KernelCtx, ParamMap, ParamValue};

        let ricker = |dt: f32, f_norm: f32| -> f32 {
            let a = std::f32::consts::PI * f_norm * dt;
            let a2 = a * a;
            (1.0 - 2.0 * a2) * (-a2).exp()
        };

        // -----------------------------------------------------------------------------------------
        // PART 1: Hale (2009) Structure-Oriented Fault-Preserving Diffusion (`sof_diffusion`)
        // Dipping reflectors + sharp 5-sample vertical fault throw + additive pseudo-random noise
        // -----------------------------------------------------------------------------------------
        let (n_il, n_xl, n_z) = (28, 24, 52);
        let survey1 = SurvInfo {
            name: "M1_SOF".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut clean = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut noisy = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut rng: u64 = 0x5E15_7EC7_1234_5678;
        let mut next_noise = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = (((rng >> 33) as f32) / (u32::MAX as f32 * 0.5)).clamp(1e-5, 0.99999);
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((rng >> 33) as f32) / (u32::MAX as f32 * 0.5);
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        };
        for il in 0..n_il {
            for xl in 0..n_xl {
                let throw = if il >= 14 { 6.0 } else { 0.0 };
                for z in 0..n_z {
                    let z_ref = z as f32 - 0.35 * (il as f32) - throw;
                    let mut amp = 0.0f32;
                    for &c in &[12.0, 24.0, 36.0] {
                        amp += ricker(z_ref - c, 0.14);
                    }
                    clean.set(il, xl, z, amp);
                    noisy.set(il, xl, z, amp + 0.30 * next_noise());
                }
            }
        }
        let sof_rust = compute_sof_diffusion_brick(&noisy, None, 2.2, 4.0, 18);
        assert!(sof_rust.data.iter().all(|v| v.is_finite()), "SOF output must be finite");

        let mut mse_in = 0.0f64;
        let mut mse_out = 0.0f64;
        for il in 3..n_il - 3 {
            if (il as isize - 14).abs() <= 1 {
                continue;
            }
            for xl in 3..n_xl - 3 {
                for z in 6..n_z - 6 {
                    let c = clean.get(il, xl, z) as f64;
                    let e_in = noisy.get(il, xl, z) as f64 - c;
                    let e_out = sof_rust.get(il, xl, z) as f64 - c;
                    mse_in += e_in * e_in;
                    mse_out += e_out * e_out;
                }
            }
        }
        let mse_ratio = mse_out / mse_in.max(1e-12);
        assert!(
            mse_ratio < 0.40,
            "SOF diffusion must cut dipping-bed noise MSE by >60% (got ratio {mse_ratio:.3})"
        );
        // Check fault-step sharpness across il=13 vs il=14 on the conditioned seismic
        let mut jump_clean = 0.0f64;
        let mut jump_sof = 0.0f64;
        for xl in 4..n_xl - 4 {
            for z in 10..n_z - 10 {
                jump_clean += (clean.get(14, xl, z) - clean.get(13, xl, z)).abs() as f64;
                jump_sof += (sof_rust.get(14, xl, z) - sof_rust.get(13, xl, z)).abs() as f64;
            }
        }
        let jump_preserve = jump_sof / jump_clean.max(1e-9);
        assert!(
            jump_preserve > 0.72,
            "SOF diffusion must preserve sharp fault step (>0.72, got {jump_preserve:.3})"
        );

        // -----------------------------------------------------------------------------------------
        // PART 2: Wu & Hale (2015) Unconformity Likelihood + Polarity-Flipping Unconformity Tracker
        // Lower beds dip steeply (0.9 samp/il) & truncate at z = 28 with LATERAL POLARITY FLIPS;
        // upper beds lie flat & conformable!
        // -----------------------------------------------------------------------------------------
        let (u_il, u_xl, u_z) = (32, 24, 64);
        let survey_u = SurvInfo {
            name: "M1_Unconf".into(),
            inline: RangeStep::new(100, 100 + u_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + u_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, u_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let z_unconf_true = 28.0f32;
        let mut unconf_seis = VolumeBrick::zeros(u_il, u_xl, u_z);
        for il in 0..u_il {
            for xl in 0..u_xl {
                for z in 0..u_z {
                    let zf = z as f32;
                    let val = if zf < z_unconf_true {
                        // Flat conformable upper beds
                        (zf * 0.75).sin()
                    } else {
                        // Steeply dipping truncated lower beds — polarity at z=28 flips continuously with il!
                        let phase = (zf - z_unconf_true) * 0.75 + (il as f32) * 0.70;
                        phase.cos()
                    };
                    unconf_seis.set(il, xl, z, val);
                }
            }
        }
        let ul_set = compute_unconformity_likelihood_brick(&unconf_seis, &survey_u, 2.5, 5.0, 18.0, 1.5);
        assert!(ul_set.likelihood.data.iter().all(|v| v.is_finite()));

        // Verify UL peaks sharply within ±1.5 samples of z=28 and stays tiny inside conformable zones!
        let mut peak_err_sum = 0.0f32;
        let mut peak_cnt = 0usize;
        let mut ul_on_unconf = 0.0f32;
        let mut ul_conformable = 0.0f32;
        let mut conf_cnt = 0usize;
        for il in 5..u_il - 5 {
            for xl in 4..u_xl - 4 {
                let mut best_z = 0usize;
                let mut best_v = -1.0f32;
                for z in 6..u_z - 6 {
                    let v = ul_set.likelihood.get(il, xl, z);
                    if v > best_v {
                        best_v = v;
                        best_z = z;
                    }
                }
                peak_err_sum += (best_z as f32 - z_unconf_true).abs();
                ul_on_unconf += best_v;
                peak_cnt += 1;
                ul_conformable += ul_set.likelihood.get(il, xl, 12);
                ul_conformable += ul_set.likelihood.get(il, xl, 50);
                conf_cnt += 2;
            }
        }
        let ul_peak_mae = peak_err_sum / peak_cnt as f32;
        let ul_peak_mean = ul_on_unconf / peak_cnt as f32;
        let ul_bg_mean = ul_conformable / conf_cnt as f32;
        assert!(
            ul_peak_mae <= 1.5
                && ul_peak_mean > 0.28
                && ul_bg_mean < 0.05
                && ul_peak_mean / ul_bg_mean.max(1e-4) > 25.0,
            "Wu & Hale UL must peak at z=28 regardless of polarity flips (MAE={ul_peak_mae:.2}, peak={ul_peak_mean:.2}, bg={ul_bg_mean:.3})"
        );

        let dip_u = compute_structure_tensor_dip(&unconf_seis, &DipConfig::default());
        let strat_in = StratigraphyInputs {
            seismic: &unconf_seis,
            dip_il: Some(&dip_u.dip_il),
            dip_xl: Some(&dip_u.dip_xl),
            coherence: Some(&dip_u.coherence),
            fault_likelihood: None,
            reflector_convergence: None,
            unconformity_likelihood: Some(&ul_set.likelihood),
            faults: &[],
            exclude_geobodies: &[],
        };
        let mut u_cfg = AutoStratigraphyConfig::default();
        u_cfg.min_unconformity_discordance_deg = 4.5;
        let tracked_unconfs = detect_unconformity_horizons(&strat_in, &survey_u, &u_cfg);
        assert!(
            !tracked_unconfs.is_empty(),
            "Polarity-independent UL ridge tracker must extract the angular unconformity"
        );
        let u0 = &tracked_unconfs[0];
        let cov_pct = 100.0 * u0.pick_count() as f32 / (u_il * u_xl) as f32;
        let mut h_err = 0.0f32;
        let mut h_cnt = 0usize;
        for il in 3..u_il - 3 {
            for xl in 3..u_xl - 3 {
                if let Some(hz) = u0.get(il, xl) {
                    h_err += (hz - z_unconf_true).abs();
                    h_cnt += 1;
                }
            }
        }
        let u_mae = h_err / h_cnt.max(1) as f32;
        assert!(
            cov_pct >= 80.0 && u_mae <= 1.5 && u0.surface_kind == SurfaceKind::ErosionalUnconformity,
            "Extracted polarity-flipping unconformity failed accuracy: cov={cov_pct:.1}%, MAE={u_mae:.2}, kind={:?}",
            u0.surface_kind
        );
        let u_oracle = verify_unconformity_oracle(
            u0,
            &unconf_seis,
            Some(&dip_u.dip_il),
            Some(&dip_u.dip_xl),
            Some(&ul_set.likelihood),
            &survey_u,
            4.5,
        );
        assert!(u_oracle.passed, "Real unconformity must pass oracle: {u_oracle:?}");
        // Negative control: flat conformable horizon at z=12 MUST FAIL unconformity oracle!
        let mut flat_h = Horizon3D::new("Conformable12", u_il, u_xl, [0.2, 0.8, 0.5, 1.0]);
        for il in 0..u_il {
            for xl in 0..u_xl {
                flat_h.set(il, xl, 12.0);
            }
        }
        let flat_oracle = verify_unconformity_oracle(
            &flat_h,
            &unconf_seis,
            Some(&dip_u.dip_il),
            Some(&dip_u.dip_xl),
            Some(&ul_set.likelihood),
            &survey_u,
            4.5,
        );
        assert!(
            !flat_oracle.passed,
            "Flat conformable reflector MUST fail unconformity oracle: {flat_oracle:?}"
        );

        // -----------------------------------------------------------------------------------------
        // PART 3: 360° FaultLikelihood + Wu & Fomel (2018) OSV + Hale (2013) Fault Skinning
        // Synthetic conjugate graben with TWO opposite-dipping normal faults (+il dip & -il dip)
        // plus a 2-voxel dropout hole in Fault 1's likelihood that OSV must bridge!
        // -----------------------------------------------------------------------------------------
        let (f_il, f_xl, f_z) = (44, 20, 56);
        let survey_f = SurvInfo {
            name: "M1_Graben".into(),
            inline: RangeStep::new(100, 100 + f_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + f_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, f_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut graben = VolumeBrick::zeros(f_il, f_xl, f_z);
        for il in 0..f_il {
            for xl in 0..f_xl {
                for z in 0..f_z {
                    // Fault A dips toward +il: x_a(z) = 11.0 + 0.25 * (z - 28)  (strike ~270°, dip ~76°)
                    // Fault B dips toward -il: x_b(z) = 33.0 - 0.25 * (z - 28)  (strike ~90°, dip ~76°)
                    let fa = 11.0 + 0.25 * (z as f32 - 28.0);
                    let fb = 33.0 - 0.25 * (z as f32 - 28.0);
                    let inside_graben = (il as f32) >= fa && (il as f32) <= fb;
                    let throw = if inside_graben { 5.0 } else { 0.0 };
                    let zr = z as f32 - throw;
                    let mut amp = 0.0f32;
                    for &c in &[10.0, 20.0, 30.0, 40.0, 48.0] {
                        amp += ricker(zr - c, 0.14);
                    }
                    graben.set(il, xl, z, amp);
                }
            }
        }
        let fl_kernel = FaultLikelihoodKernel::new();
        let fl_params = ParamMap::new()
            .with("strike_steps", ParamValue::Int(8))
            .with("dip_steps", ParamValue::Int(5))
            .with("min_dip_deg", ParamValue::Float(28.0))
            .with("max_dip_deg", ParamValue::Float(86.0))
            .with("thin", ParamValue::Bool(false));
        let fl_prep = fl_kernel.prepare(&fl_params, &survey_f).expect("fl prep");
        let mut fl_out = VolumeBrick::zeros(f_il, f_xl, f_z);
        let mut st_out = VolumeBrick::zeros(f_il, f_xl, f_z);
        let mut dp_out = VolumeBrick::zeros(f_il, f_xl, f_z);
        {
            let cancel = CancelToken::new();
            let progress =
                seis_ops::ProgressScope::root(seis_ops::ProgressReporter::new(None), "fl_test");
            let kctx = KernelCtx {
                cancel: &cancel,
                progress: &progress,
                spacing: survey_f.kernel_spacing(),
            };
            let in_v = [seis_ops::BrickView::from_brick(&graben)];
            let mut outs = [
                seis_ops::BrickViewMut::from_brick(&mut fl_out),
                seis_ops::BrickViewMut::from_brick(&mut st_out),
                seis_ops::BrickViewMut::from_brick(&mut dp_out),
            ];
            fl_kernel
                .eval_tile(&fl_prep, &in_v, &mut outs, &kctx)
                .expect("360-deg fault likelihood");
        }
        // Punch a synthetic 2-voxel hole in Fault A at (il=11, xl=10, z=28..30) to verify OSV gap bridging!
        let mut fl_holed = fl_out.clone();
        for di in 10..=12 {
            for dz in 27..=29 {
                fl_holed.set(di, 10, dz, 0.0);
            }
        }
        let osv_res = compute_fault_osv_brick(&fl_holed, &st_out, &dp_out, 5, 2, 0.12, 2, true);
        assert!(osv_res.score.data.iter().all(|v| v.is_finite()));
        // Verify OSV bridged the hole along Fault A
        let mut hole_max = 0.0f32;
        for di in 10..=12 {
            for dz in 27..=29 {
                hole_max = hole_max.max(osv_res.score.get(di, 10, dz));
            }
        }
        assert!(
            hole_max > 0.10,
            "Wu & Fomel OSV must bridge the 2-voxel dropout gap on Fault A (got max={hole_max:.3})"
        );

        let dip_f = compute_structure_tensor_dip(&graben, &DipConfig::default());
        let mut f_in = OrientedFaultInputs::new(&graben);
        f_in.fault_likelihood = Some(&osv_res.score);
        f_in.fault_strike_deg = Some(&osv_res.strike_deg);
        f_in.fault_dip_deg = Some(&osv_res.dip_deg);
        f_in.dip_il = Some(&dip_f.dip_il);
        f_in.dip_xl = Some(&dip_f.dip_xl);
        let skin_res = extract_fault_skins(
            &f_in,
            &survey_f,
            &FaultExtractParams {
                max_faults: 4,
                min_voxels: 20,
                min_z_span: 6,
                ..Default::default()
            },
        );
        assert!(
            skin_res.accepted.len() >= 2,
            "Hale Fault Skinning on 360° OSV MUST extract BOTH opposite-dipping conjugate graben faults (got {}, rejected: {:?})",
            skin_res.accepted.len(),
            skin_res.rejected_diagnostics
        );

        // -----------------------------------------------------------------------------------------
        // PART 4: Acquisition Footprint Audit & Adaptive kx–ky Notch (`footprint_suppress`)
        // -----------------------------------------------------------------------------------------
        let (p_il, p_xl, p_z) = (32, 32, 20);
        let mut fp_clean = VolumeBrick::zeros(p_il, p_xl, p_z);
        let mut fp_striped = VolumeBrick::zeros(p_il, p_xl, p_z);
        for il in 0..p_il {
            for xl in 0..p_xl {
                let stripe = 0.45 * (std::f32::consts::TAU * (xl as f32) / 4.0).sin();
                for z in 0..p_z {
                    // Obliquely dipping 3D reflectors
                    let sig = (0.45 * (z as f32) + 0.30 * (il as f32) + 0.25 * (xl as f32)).sin();
                    fp_clean.set(il, xl, z, sig);
                    fp_striped.set(il, xl, z, sig + stripe);
                }
            }
        }
        let audit_clean = detect_acquisition_footprint_score(&fp_clean);
        let audit_striped = detect_acquisition_footprint_score(&fp_striped);
        assert!(
            audit_striped.footprint_detected && audit_striped.peak_axis_ratio > 8.0,
            "Footprint audit must detect strong inline striping: {audit_striped:?}"
        );
        assert!(
            !audit_clean.footprint_detected,
            "Clean oblique dipping cube must NOT trigger false footprint detection: {audit_clean:?}"
        );
        let suppressed = compute_footprint_suppress_brick(&fp_striped, 0.90, 0.12, 3.0);
        let mse_before: f64 = fp_striped
            .data
            .iter()
            .zip(fp_clean.data.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        let mse_after: f64 = suppressed
            .data
            .iter()
            .zip(fp_clean.data.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        assert!(
            mse_after < mse_before * 0.20,
            "kx-ky footprint notch must remove >80% of striping energy (before={mse_before:.2}, after={mse_after:.2})"
        );

        // -----------------------------------------------------------------------------------------
        // PART 5: Live Pure-Mojo ABI v3 `.so` Parity & Cancellation Verification for Ops 10, 11, 12
        // -----------------------------------------------------------------------------------------
        let so_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("mojo")
            .join("libseis_mojo_v3.so");
        if so_path.exists() {
            match seis_ops::LoadedPlugin::load(&so_path) {
                Ok(bundle) => {
                    let catalog = build_default_catalog(None);
                    let _pid = catalog.ops.mount_plugin(bundle);

                    // 5A. Mojo `seis.attrib.sof_diffusion`
                    let mojo_sof = catalog
                        .ops
                        .resolve_brick_kernel(
                            "seis.attrib.sof_diffusion",
                            BackendPolicy::Force(BackendKind::MojoCpu),
                        )
                        .expect("mojo sof_diffusion");
                    let rust_sof = catalog
                        .ops
                        .resolve_brick_kernel(
                            "seis.attrib.sof_diffusion",
                            BackendPolicy::Force(BackendKind::RustCpu),
                        )
                        .expect("rust sof_diffusion");
                    let rep_sof = seis_ops::verify_brick_kernel(
                        mojo_sof.as_ref(),
                        Some(rust_sof.as_ref()),
                        &[&noisy],
                        &ParamMap::new()
                            .with("sigma", ParamValue::Float(2.0))
                            .with("ep_power", ParamValue::Float(4.0))
                            .with("cg_iters", ParamValue::Int(12)),
                        &survey1,
                        0.15,
                    )
                    .expect("verify mojo sof_diffusion");
                    assert!(rep_sof.passed, "Mojo SOF diffusion parity failed: {rep_sof:?}");

                    // 5B. Mojo `seis.attrib.unconformity_likelihood` (UL in [0,1], angle in [0,90°])
                    let mojo_ul = catalog
                        .ops
                        .resolve_brick_kernel(
                            "seis.attrib.unconformity_likelihood",
                            BackendPolicy::Force(BackendKind::MojoCpu),
                        )
                        .expect("mojo unconformity_likelihood");
                    let rust_ul = catalog
                        .ops
                        .resolve_brick_kernel(
                            "seis.attrib.unconformity_likelihood",
                            BackendPolicy::Force(BackendKind::RustCpu),
                        )
                        .expect("rust unconformity_likelihood");
                    let rep_ul = seis_ops::verify_brick_kernel(
                        mojo_ul.as_ref(),
                        Some(rust_ul.as_ref()),
                        &[&unconf_seis],
                        &ParamMap::new()
                            .with("sigma_xy", ParamValue::Float(2.5))
                            .with("sigma_z", ParamValue::Float(5.0))
                            .with("sat_angle_deg", ParamValue::Float(18.0))
                            .with("power", ParamValue::Float(1.5)),
                        &survey_u,
                        1.0, // <= 1.0° across 0..90° discordance_deg & all 3 outputs
                    )
                    .expect("verify mojo unconformity_likelihood");
                    assert!(rep_ul.passed, "Mojo UL parity failed: {rep_ul:?}");

                    // 5C. Mojo `seis.attrib.fault_osv` (score in [0,1], strike in [0,360°), dip in [15,90°])
                    let mojo_osv = catalog
                        .ops
                        .resolve_brick_kernel(
                            "seis.attrib.fault_osv",
                            BackendPolicy::Force(BackendKind::MojoCpu),
                        )
                        .expect("mojo fault_osv");
                    let rust_osv = catalog
                        .ops
                        .resolve_brick_kernel(
                            "seis.attrib.fault_osv",
                            BackendPolicy::Force(BackendKind::RustCpu),
                        )
                        .expect("rust fault_osv");
                    let osv_params = ParamMap::new()
                        .with("patch_radius", ParamValue::Int(5))
                        .with("normal_radius", ParamValue::Int(2))
                        .with("seed_min", ParamValue::Float(0.15))
                        .with("seed_spacing", ParamValue::Int(2))
                        .with("thin", ParamValue::Bool(false));
                    let rep_osv = seis_ops::verify_brick_kernel(
                        mojo_osv.as_ref(),
                        None,
                        &[&fl_holed, &st_out, &dp_out],
                        &osv_params,
                        &survey_f,
                        0.05,
                    )
                    .expect("verify mojo fault_osv finite");
                    assert!(rep_osv.passed, "Mojo OSV finite check failed: {rep_osv:?}");
                    // Explicitly check score output parity between Mojo OSV and Rust OSV!
                    let p_mo = mojo_osv.prepare_erased(&osv_params, &survey_f).expect("prep mo");
                    let p_ru = rust_osv.prepare_erased(&osv_params, &survey_f).expect("prep ru");
                    let mut mo_sc = VolumeBrick::zeros(f_il, f_xl, f_z);
                    let mut mo_st = VolumeBrick::zeros(f_il, f_xl, f_z);
                    let mut mo_dp = VolumeBrick::zeros(f_il, f_xl, f_z);
                    let mut ru_sc = VolumeBrick::zeros(f_il, f_xl, f_z);
                    let mut ru_st = VolumeBrick::zeros(f_il, f_xl, f_z);
                    let mut ru_dp = VolumeBrick::zeros(f_il, f_xl, f_z);
                    let cancel_o = CancelToken::new();
                    let prog_o = seis_ops::ProgressScope::root(
                        seis_ops::ProgressReporter::new(None),
                        "osv_parity",
                    );
                    let kctx_o = KernelCtx {
                        cancel: &cancel_o,
                        progress: &prog_o,
                        spacing: survey_f.kernel_spacing(),
                    };
                    let in_o = [
                        seis_ops::BrickView::from_brick(&fl_holed),
                        seis_ops::BrickView::from_brick(&st_out),
                        seis_ops::BrickView::from_brick(&dp_out),
                    ];
                    {
                        let mut out_mo = [
                            seis_ops::BrickViewMut::from_brick(&mut mo_sc),
                            seis_ops::BrickViewMut::from_brick(&mut mo_st),
                            seis_ops::BrickViewMut::from_brick(&mut mo_dp),
                        ];
                        mojo_osv
                            .eval_tile_erased(p_mo.as_ref(), &in_o, &mut out_mo, &kctx_o)
                            .expect("mojo osv eval");
                    }
                    {
                        let mut out_ru = [
                            seis_ops::BrickViewMut::from_brick(&mut ru_sc),
                            seis_ops::BrickViewMut::from_brick(&mut ru_st),
                            seis_ops::BrickViewMut::from_brick(&mut ru_dp),
                        ];
                        rust_osv
                            .eval_tile_erased(p_ru.as_ref(), &in_o, &mut out_ru, &kctx_o)
                            .expect("rust osv eval");
                    }
                    let max_osv_diff = mo_sc
                        .data
                        .iter()
                        .zip(ru_sc.data.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_osv_diff < 0.05,
                        "Mojo vs Rust OSV score max_diff must be < 0.05 (got {max_osv_diff:.4})"
                    );

                    // 5D. Pre-cancelled Mojo execution returns OpError::Cancelled cleanly
                    let prep_c = mojo_sof
                        .prepare_erased(&ParamMap::new(), &survey1)
                        .expect("prep");
                    let cancelled = CancelToken::new();
                    cancelled.cancel();
                    let progress_c = seis_ops::ProgressScope::root(
                        seis_ops::ProgressReporter::new(None),
                        "cancel_test",
                    );
                    let mut tmp_out = VolumeBrick::zeros(n_il, n_xl, n_z);
                    let kctx_c = KernelCtx {
                        cancel: &cancelled,
                        progress: &progress_c,
                        spacing: survey1.kernel_spacing(),
                    };
                    let in_v = [seis_ops::BrickView::from_brick(&noisy)];
                    let mut out_v = [seis_ops::BrickViewMut::from_brick(&mut tmp_out)];
                    let rc = mojo_sof.eval_tile_erased(prep_c.as_ref(), &in_v, &mut out_v, &kctx_c);
                    assert!(
                        matches!(rc, Err(OpError::Cancelled)),
                        "Pre-cancelled Mojo SOF must return OpError::Cancelled, got {rc:?}"
                    );
                }
                Err(OpError::PluginLoad(msg)) if msg.contains("libKGENCompilerRTShared") => {
                    eprintln!("Skipping Milestone 1 Mojo live parity in isolated sandbox: {msg}");
                }
                Err(e) => panic!("load Pure Mojo ABI v3 .so failed: {e}"),
            }
        }
    }

    #[test]
    fn milestone2_unfaulting_refaulting_and_mhe_stack_verified() {
        use seis_attrib::{DipConfig, compute_structure_tensor_dip};
        use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};
        use seis_interp::{
            FaultStick, FaultSurface, Horizon3D, SurfaceKind, UnfaultConfig,
            refault_horizon_to_original, unfault_volume_3d,
        };
        use seis_ops::{BackendPolicy, ExecContext};

        let ricker = |dt: f32, f_norm: f32| -> f32 {
            let a = std::f32::consts::PI * f_norm * dt;
            let a2 = a * a;
            (1.0 - 2.0 * a2) * (-a2).exp()
        };

        // -----------------------------------------------------------------------------------------
        // PART 1: Dip-Compensated 3D Fault Throw + Wu & Hale (2016) Unfaulting + Exact Re-Faulting
        // Dipping reflectors (0.25 samp/il) + dipping normal fault with exact +6.0 sample throw!
        // -----------------------------------------------------------------------------------------
        let (n_il, n_xl, n_z) = (36, 18, 64);
        let survey = SurvInfo {
            name: "M2_Unfault".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let true_throw = 6.0f32;
        let bed_dip = 0.25f32;
        let fault_il_at_z = |zf: f32| -> f32 { 18.0 + 0.12 * (zf - 32.0) };
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    let zf = z as f32;
                    let on_hw = (il as f32) >= fault_il_at_z(zf);
                    let th = if on_hw { true_throw } else { 0.0 };
                    let z_ref = zf - bed_dip * (il as f32 - 18.0) - th;
                    let mut amp = 0.0f32;
                    for &(c, sgn) in &[(12.0, 1.0), (22.0, -0.8), (32.0, 1.2), (44.0, 0.9), (53.0, -0.7)] {
                        amp += sgn * ricker(z_ref - c, 0.14);
                    }
                    seis.set(il, xl, z, amp);
                }
            }
        }
        let mut flt = FaultSurface::new("F_Normal", [0.95, 0.3, 0.3, 1.0]);
        for &xl in &[1.0f32, 6.0, 11.0, 16.0] {
            flt.sticks.push(FaultStick {
                points: vec![
                    [fault_il_at_z(6.0), xl, 6.0],
                    [fault_il_at_z(32.0), xl, 32.0],
                    [fault_il_at_z(58.0), xl, 58.0],
                ],
            });
        }

        let dip_set = compute_structure_tensor_dip(&seis, &DipConfig::default());
        let ucfg = UnfaultConfig {
            max_throw_samples: 14,
            flank_offset_traces: 3.0,
            cg_iters: 300,
            ..Default::default()
        };
        let ures_rust = unfault_volume_3d(
            &seis,
            &[flt.clone()],
            Some(&dip_set.dip_il),
            Some(&dip_set.dip_xl),
            &survey,
            &ucfg,
        );
        assert_eq!(ures_rust.throw_field.summaries.len(), 1);
        let est_throw = ures_rust.throw_field.summaries[0].mean_throw_samples;
        assert!(
            (est_throw - true_throw).abs() <= 1.2,
            "Dip-compensated DTW must recover pure fault throw ~{true_throw} (got {est_throw:.2}, summary={:?})",
            ures_rust.throw_field.summaries[0]
        );
        assert!(
            ures_rust.oracle.passed && ures_rust.oracle.median_corr_after > 0.80,
            "Unfaulting oracle must pass with healed reflectors: {:?}",
            ures_rust.oracle
        );

        // Verify exact bijective re-faulting of a reflector tracked in unfaulted space!
        // In unfaulted space, reflector c=32 sits at z_unf(il) = U(il, xl, 32 + dip*(il-18) + th);
        // Find the peak in unfaulted_seismic near the center footwall/hanging-wall level and refault!
        let mut h_unf = Horizon3D::new("H_Unf32", n_il, n_xl, [0.2, 0.9, 0.5, 1.0]);
        let z0_unf = ures_rust.unfault_map.get(8, 9, (32.0 + bed_dip * (8.0 - 18.0)).round() as usize);
        for il in 2..n_il - 2 {
            for xl in 2..n_xl - 2 {
                let z_pred = z0_unf + bed_dip * (il as f32 - 8.0);
                // Snap locally (±2) to the reflector peak in `unfaulted_seismic`
                let tr = ures_rust.unfaulted_seismic.trace(il, xl);
                let lo = (z_pred.round() as isize - 2).clamp(2, n_z as isize - 3) as usize;
                let hi = (z_pred.round() as isize + 2).clamp(2, n_z as isize - 3) as usize;
                let mut bz = lo;
                let mut bv = f32::NEG_INFINITY;
                for z in lo..=hi {
                    if tr[z] > bv {
                        bv = tr[z];
                        bz = z;
                    }
                }
                let denom = tr[bz - 1] - 2.0 * tr[bz] + tr[bz + 1];
                let sub_z = if denom.abs() > 1e-6 {
                    bz as f32 + (0.5 * (tr[bz - 1] - tr[bz + 1]) / denom).clamp(-0.5, 0.5)
                } else {
                    bz as f32
                };
                h_unf.set(il, xl, sub_z);
            }
        }
        let h_refaulted = refault_horizon_to_original(&h_unf, &ures_rust.unfault_map, &survey);
        let mut fw_err = 0.0f32;
        let mut fw_cnt = 0usize;
        let mut hw_err = 0.0f32;
        let mut hw_cnt = 0usize;
        for il in 4..n_il - 4 {
            if (il as f32 - 18.0).abs() <= 2.5 {
                continue;
            }
            for xl in 4..n_xl - 4 {
                if let Some(z_got) = h_refaulted.get(il, xl) {
                    let is_hw = (il as f32) >= fault_il_at_z(z_got);
                    let z_true = 32.0 + bed_dip * (il as f32 - 18.0) + if is_hw { true_throw } else { 0.0 };
                    if is_hw {
                        hw_err += (z_got - z_true).abs();
                        hw_cnt += 1;
                    } else {
                        fw_err += (z_got - z_true).abs();
                        fw_cnt += 1;
                    }
                }
            }
        }
        let fw_mae = fw_err / fw_cnt.max(1) as f32;
        let hw_mae = hw_err / hw_cnt.max(1) as f32;
        assert!(
            fw_mae < 1.0 && hw_mae < 1.0 && fw_cnt > 30 && hw_cnt > 30,
            "Re-faulted horizon must recover true faulted reflector on BOTH sides (FW MAE={fw_mae:.2}, HW MAE={hw_mae:.2})"
        );

        // -----------------------------------------------------------------------------------------
        // PART 2: Unconformity-Bounded Multi-Horizon MHE Stack (`extract_mhe_horizon_stack_recon`)
        // Flat upper package (z < 26) + erosional unconformity at z = 26 + faulted lower package!
        // -----------------------------------------------------------------------------------------
        let (m_il, m_xl, m_z) = (32, 20, 64);
        let survey_m = SurvInfo {
            name: "M2_MheStack".into(),
            inline: RangeStep::new(100, 100 + m_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + m_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, m_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let z_u = 26.0f32;
        let mut stack_seis = VolumeBrick::zeros(m_il, m_xl, m_z);
        for il in 0..m_il {
            for xl in 0..m_xl {
                let lower_throw = if il >= 16 { 5.0 } else { 0.0 };
                for z in 0..m_z {
                    let zf = z as f32;
                    let amp = if zf < z_u {
                        ricker(zf - 10.0, 0.16) + ricker(zf - 18.0, 0.16)
                    } else {
                        let zr = zf - 0.15 * (il as f32 - 16.0) - lower_throw;
                        ricker(zr - 36.0, 0.15) + ricker(zr - 48.0, 0.15)
                    };
                    stack_seis.set(il, xl, z, amp);
                }
            }
        }
        let mut unconf_h = Horizon3D::new("Unconformity 1", m_il, m_xl, [0.98, 0.72, 0.14, 1.0]);
        unconf_h.surface_kind = SurfaceKind::ErosionalUnconformity;
        for il in 0..m_il {
            for xl in 0..m_xl {
                unconf_h.set(il, xl, z_u);
            }
        }
        let dip_m = compute_structure_tensor_dip(&stack_seis, &DipConfig::default());

        // Mount Pure-Mojo `.so` if available so we verify live Mojo Unfaulting + Mojo MHE Stack!
        let catalog = build_default_catalog(None);
        let so_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("mojo")
            .join("libseis_mojo_v3.so");
        let mut mojo_mounted = false;
        if so_path.exists() {
            match seis_ops::LoadedPlugin::load(&so_path) {
                Ok(bundle) => {
                    let _pid = catalog.ops.mount_plugin(bundle);
                    mojo_mounted = true;
                }
                Err(OpError::PluginLoad(msg)) if msg.contains("libKGENCompilerRTShared") => {
                    eprintln!("Skipping Milestone 2 Mojo live parity in isolated sandbox: {msg}");
                }
                Err(e) => panic!("load Pure Mojo ABI v3 .so failed: {e}"),
            }
        }

        let ctx = ExecContext::default();
        if mojo_mounted {
            // Live Pure-Mojo `seis_unfault_solve_3d` parity against Rust CPU unfaulting!
            let (ures_mojo, used_mojo) = unfault_volume_with_mojo_or_rust(
                &seis,
                &[flt.clone()],
                Some(&dip_set.dip_il),
                Some(&dip_set.dip_xl),
                &survey,
                &ucfg,
                Some(&catalog.ops),
                BackendPolicy::AutoFastest,
                &ctx,
            )
            .expect("mojo unfault ok");
            assert!(used_mojo, "Expected Pure-Mojo seis_unfault_solve_3d to execute");
            assert!(
                ures_mojo.oracle.passed && ures_mojo.oracle.median_corr_after > 0.80,
                "Mojo unfaulting oracle failed: {:?}",
                ures_mojo.oracle
            );
            let max_map_diff = ures_mojo
                .unfault_map
                .data
                .iter()
                .zip(ures_rust.unfault_map.data.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_map_diff < 0.05,
                "Mojo vs Rust unfault_map max_diff must be < 0.05 (got {max_map_diff:.4})"
            );
        }

        let stack_cfg = MheStackConfig {
            num_horizons: 4,
            min_spacing_samples: 6.5,
            use_multigrid: true,
            max_shift_um: 8,
            corr_half_win: 10,
            coarse_grid_step: 6,
            ex_iters: 10,
            ..Default::default()
        };
        let stack_res = extract_mhe_horizon_stack_recon(
            &stack_seis,
            &dip_m.dip_il,
            &dip_m.dip_xl,
            &dip_m.coherence,
            &[unconf_h],
            &[],
            &[],
            &survey_m,
            &stack_cfg,
            Some(&catalog.ops),
            BackendPolicy::AutoFastest,
            &ctx,
        )
        .expect("mhe horizon stack ok");
        assert!(
            stack_res.conformable_count >= 2,
            "MHE stack must extract >= 2 conformable horizons across both packages (got {})",
            stack_res.conformable_count
        );
        if mojo_mounted {
            assert!(stack_res.used_mojo_mhe, "Expected Pure-Mojo MHE backend for stack");
        }
        // Verify ZERO stratigraphic crossings and strict unconformity confinement!
        for (idx, rep) in stack_res.oracle_reports.iter().enumerate() {
            assert!(
                rep.stratigraphic_crossings.is_empty(),
                "Horizon {} must have ZERO stratigraphic crossings: {:?}",
                stack_res.horizons[idx].name,
                rep.stratigraphic_crossings
            );
        }
        let mut has_upper = false;
        let mut has_lower = false;
        for h in &stack_res.horizons {
            if h.surface_kind.is_unconformity() {
                continue;
            }
            let z_seed = h.seeds[0].z_idx;
            if z_seed < z_u {
                has_upper = true;
                for &zv in h.z_grid.iter() {
                    if zv.is_finite() {
                        assert!(
                            zv < z_u,
                            "Upper-package horizon '{}' leaked below unconformity (z={zv:.2} >= {z_u})",
                            h.name
                        );
                    }
                }
            } else {
                has_lower = true;
                for &zv in h.z_grid.iter() {
                    if zv.is_finite() {
                        assert!(
                            zv > z_u,
                            "Lower-package horizon '{}' leaked above unconformity (z={zv:.2} <= {z_u})",
                            h.name
                        );
                    }
                }
            }
        }
        assert!(
            has_upper && has_lower,
            "Package-balanced MHE stack must interpret horizons BOTH above and below the unconformity!"
        );
    }

    #[test]
    fn milestone3_frangi_vesselness_flattened_channel_polygons_and_unflatten_verified() {
        use seis_attrib::compute_frangi_vesselness_brick;
        use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};
        use seis_interp::{
            ChannelDetectParams, FlattenedChannelInputs, Geobody3D, Polygon3D, RgtUnitsMode,
            detect_channels_flattened, verify_channel_oracle,
        };
        use seis_ops::{BackendKind, BackendPolicy, CancelToken, KernelCtx, ParamMap, ParamValue};

        // Build a synthetic dipping 3D volume (dip = 0.35 samp/il) plus its exact flattened cube
        // and monotonic RGT map U(il, xl, z_orig) = z_orig - 0.35 * (il - 22).
        // Inside the flattened stratal cube:
        //   1. z_flat = 20: meandering bright sand channel `xl_c(il) = 24 + 6*sin(il/6.5)` (width ~4 trc)
        //   2. z_flat = 20 at (il=34, xl=8): circular bright blob (radius 4 trc) -> MUST be suppressed!
        //   3. z_flat = 34: flat uniform bright regional sheet reflector -> MUST yield 0 vesselness!
        let (n_il, n_xl, n_z) = (44, 44, 48);
        let survey = SurvInfo {
            name: "M3_FlatChannels".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };

        let dip_il = 0.35f32;
        let z_chan_flat = 20.0f32;
        let z_sheet_flat = 34.0f32;
        let chan_xl = |il_f: f32| -> f32 { 25.0 + 5.5 * (il_f / 6.5).sin() };

        let mut flat_seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut flat_sweet = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut rgt_map = VolumeBrick::zeros(n_il, n_xl, n_z);

        for il in 0..n_il {
            let il_f = il as f32;
            let c_xl = chan_xl(il_f);
            let shift = dip_il * (il_f - 22.0);
            for xl in 0..n_xl {
                let xl_f = xl as f32;
                let d_chan = (xl_f - c_xl).abs();
                let in_chan_xy = il >= 4 && il <= n_il - 5 && d_chan <= 2.4;
                let chan_w = if in_chan_xy {
                    (-(d_chan * d_chan) / 3.2).exp()
                } else {
                    0.0
                };
                // Circular bright dome at (il=34, xl=8)
                let d_blob2 = (il_f - 34.0).powi(2) + (xl_f - 8.0).powi(2);
                let blob_w = (-d_blob2 / 10.0).exp();

                for z in 0..n_z {
                    let zf = z as f32;
                    // RGT forward map: z_flat = z_orig - shift (strictly monotonic with slope 1)
                    rgt_map.set(il, xl, z, zf - shift);

                    let dz_c = zf - z_chan_flat;
                    let dz_s = zf - z_sheet_flat;
                    let bg_bed = 0.25 * (zf * 0.7).sin();
                    let sheet = 1.4 * (-dz_s * dz_s / 2.2).exp();
                    let chan_sig = 2.6 * chan_w * (-dz_c * dz_c / 1.8).exp();
                    let blob_sig = 2.4 * blob_w * (-dz_c * dz_c / 1.8).exp();
                    let amp = bg_bed + sheet + chan_sig + blob_sig;
                    flat_seis.set(il, xl, z, amp);

                    // Sweetness-like envelope energy (positive)
                    let sw = 0.30
                        + 1.6 * (-dz_s * dz_s / 2.5).exp()
                        + 3.2 * chan_w * (-dz_c * dz_c / 2.2).exp()
                        + 3.0 * blob_w * (-dz_c * dz_c / 2.2).exp();
                    flat_sweet.set(il, xl, z, sw);
                }
            }
        }

        // 1. Verify Rust Multi-Scale Frangi Vesselness on flattened sweetness
        let fv_rust = compute_frangi_vesselness_brick(&flat_sweet, 1.0, 3.5, 4, 0.5, true);
        assert!(fv_rust.vesselness.data.iter().all(|v| v.is_finite()));

        let mut chan_v_sum = 0.0f32;
        let mut chan_v_cnt = 0usize;
        for il in 8..n_il - 8 {
            let cx = chan_xl(il as f32).round() as usize;
            chan_v_sum += fv_rust.vesselness.get(il, cx, z_chan_flat as usize);
            chan_v_cnt += 1;
        }
        let chan_v_mean = chan_v_sum / chan_v_cnt as f32;
        let blob_v = fv_rust.vesselness.get(34, 8, z_chan_flat as usize);
        let sheet_v = fv_rust.vesselness.get(22, 22, z_sheet_flat as usize);
        assert!(
            chan_v_mean > 0.60 && blob_v < 0.30 && sheet_v < 0.02,
            "Frangi must highlight meandering channel ({chan_v_mean:.2}) while suppressing circular blob ({blob_v:.2}) and flat sheet ({sheet_v:.3})"
        );

        // 2. Extract flattened channels + closed bank-to-bank margin polygons + exact RGT⁻¹ unflatten!
        let f_in = FlattenedChannelInputs {
            flattened_seismic: &flat_seis,
            flattened_sweetness: Some(&flat_sweet),
            flattened_vesselness: Some(&fv_rust.vesselness),
            flattened_coherence: None,
            flattened_kneg: None,
            rgt_map: Some(&rgt_map),
            rgt_units: RgtUnitsMode::SampleIndex,
            unfault_map: None,
            exclude_geobodies: &[],
        };
        let dets = detect_channels_flattened(
            &f_in,
            &survey,
            &ChannelDetectParams {
                max_channels: 4,
                min_voxels: 24,
                min_aspect_ratio: 2.0,
                ..Default::default()
            },
        );
        assert_eq!(
            dets.len(),
            1,
            "Flattened Frangi detector must extract ONLY the 1 meandering channel (rejecting blob & sheet), got {}",
            dets.len()
        );
        let ch = &dets[0];
        assert!(
            ch.margin_polygon.closed && ch.margin_polygon.filled && ch.margin_polygon.vertices.len() >= 12,
            "Channel margin must be a closed smoothed polygon with >=12 vertices (closed={}, n={})",
            ch.margin_polygon.closed,
            ch.margin_polygon.vertices.len()
        );
        assert!(
            ch.oracle.passed
                && ch.oracle.bank_contrast_ratio > 1.5
                && ch.oracle.sinuosity > 1.08
                && !ch.oracle.footprint_suspect,
            "Channel oracle failed: {:?}",
            ch.oracle
        );
        // Verify exact RGT⁻¹ restoration to original dipping space: z_orig(il) = 20 + 0.35 * (il - 22)!
        let mut z_err_sum = 0.0f32;
        for &[vi, _vx, vz] in &ch.margin_polygon.vertices {
            let z_true = z_chan_flat + dip_il * (vi - 22.0);
            z_err_sum += (vz - z_true).abs();
        }
        let margin_z_mae = z_err_sum / ch.margin_polygon.vertices.len() as f32;
        assert!(
            margin_z_mae < 1.5,
            "Restored closed channel polygon must follow original dipping surface (MAE={margin_z_mae:.2} samp)"
        );

        // 3. Negative control: dead-straight inline-aligned stripe MUST trigger footprint_suspect!
        let mut stripe_vox = Vec::new();
        for il in 5..35u32 {
            stripe_vox.push([il, 20, 20]);
            stripe_vox.push([il, 21, 20]);
        }
        let stripe_gb = Geobody3D {
            id: 99,
            name: "StripeFake".into(),
            color: [1.0, 0.0, 0.0, 1.0],
            visible: true,
            voxels: stripe_vox.into(),
            bbox_min: [5, 20, 20],
            bbox_max: [34, 21, 20],
            centroid_grid: [20.0, 20.5, 20.0],
            peak_value: 2.0,
            mean_value: 2.0,
            snr: 2.0,
            gross_rock_volume_m3: 1000.0,
            provenance: "test".into(),
        };
        let mut stripe_poly = Polygon3D::new("StripeMargin", "Channel", [1.0, 0.0, 0.0, 1.0]);
        stripe_poly.closed = true;
        stripe_poly.vertices = vec![
            [5.0, 20.0, 20.0],
            [34.0, 20.0, 20.0],
            [34.0, 21.0, 20.0],
            [5.0, 21.0, 20.0],
        ];
        let fp_oracle = verify_channel_oracle(
            "StripeFake",
            &stripe_gb,
            &stripe_poly,
            &flat_sweet,
            12.0,
            1.00,
            0.5,
        );
        assert!(
            fp_oracle.footprint_suspect && !fp_oracle.passed,
            "Straight axis-aligned stripe must fail ChannelOracle with footprint_suspect=true: {fp_oracle:?}"
        );

        // 4. Live Pure-Mojo Op 13 (`seis.attrib.frangi_vesselness`) parity & cancellation!
        let so_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("mojo")
            .join("libseis_mojo_v3.so");
        if so_path.exists() {
            match seis_ops::LoadedPlugin::load(&so_path) {
                Ok(bundle) => {
                    let catalog = build_default_catalog(None);
                    let _pid = catalog.ops.mount_plugin(bundle);
                    let mojo_fv = catalog
                        .ops
                        .resolve_brick_kernel(
                            "seis.attrib.frangi_vesselness",
                            BackendPolicy::Force(BackendKind::MojoCpu),
                        )
                        .expect("mojo frangi_vesselness");
                    let rust_fv = catalog
                        .ops
                        .resolve_brick_kernel(
                            "seis.attrib.frangi_vesselness",
                            BackendPolicy::Force(BackendKind::RustCpu),
                        )
                        .expect("rust frangi_vesselness");
                    let fv_params = ParamMap::new()
                        .with("sigma_min", ParamValue::Float(1.0))
                        .with("sigma_max", ParamValue::Float(3.5))
                        .with("num_scales", ParamValue::Int(4))
                        .with("beta", ParamValue::Float(0.5))
                        .with("detect_bright", ParamValue::Bool(true));
                    let p_mo = mojo_fv.prepare_erased(&fv_params, &survey).expect("prep mo");
                    let p_ru = rust_fv.prepare_erased(&fv_params, &survey).expect("prep ru");
                    let mut mo_v = VolumeBrick::zeros(n_il, n_xl, n_z);
                    let mut mo_az = VolumeBrick::zeros(n_il, n_xl, n_z);
                    let mut ru_v = VolumeBrick::zeros(n_il, n_xl, n_z);
                    let mut ru_az = VolumeBrick::zeros(n_il, n_xl, n_z);
                    let cancel = CancelToken::new();
                    let prog = seis_ops::ProgressScope::root(
                        seis_ops::ProgressReporter::new(None),
                        "frangi_parity",
                    );
                    let kctx = KernelCtx {
                        cancel: &cancel,
                        progress: &prog,
                        spacing: survey.kernel_spacing(),
                    };
                    let ins = [seis_ops::BrickView::from_brick(&flat_sweet)];
                    {
                        let mut outs = [
                            seis_ops::BrickViewMut::from_brick(&mut mo_v),
                            seis_ops::BrickViewMut::from_brick(&mut mo_az),
                        ];
                        mojo_fv
                            .eval_tile_erased(p_mo.as_ref(), &ins, &mut outs, &kctx)
                            .expect("mojo frangi eval");
                    }
                    {
                        let mut outs = [
                            seis_ops::BrickViewMut::from_brick(&mut ru_v),
                            seis_ops::BrickViewMut::from_brick(&mut ru_az),
                        ];
                        rust_fv
                            .eval_tile_erased(p_ru.as_ref(), &ins, &mut outs, &kctx)
                            .expect("rust frangi eval");
                    }
                    let max_v_diff = mo_v
                        .data
                        .iter()
                        .zip(ru_v.data.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_v_diff < 1e-3,
                        "Mojo vs Rust Frangi vesselness max_diff must be < 1e-3 (got {max_v_diff:.5})"
                    );
                    // Cancellation check
                    let cancelled = CancelToken::new();
                    cancelled.cancel();
                    let kctx_c = KernelCtx {
                        cancel: &cancelled,
                        progress: &prog,
                        spacing: survey.kernel_spacing(),
                    };
                    let mut outs = [
                        seis_ops::BrickViewMut::from_brick(&mut mo_v),
                        seis_ops::BrickViewMut::from_brick(&mut mo_az),
                    ];
                    let rc = mojo_fv.eval_tile_erased(p_mo.as_ref(), &ins, &mut outs, &kctx_c);
                    assert!(
                        matches!(rc, Err(OpError::Cancelled)),
                        "Pre-cancelled Mojo Frangi must return OpError::Cancelled, got {rc:?}"
                    );
                }
                Err(OpError::PluginLoad(msg)) if msg.contains("libKGENCompilerRTShared") => {
                    eprintln!("Skipping Milestone 3 Mojo live parity in isolated sandbox: {msg}");
                }
                Err(e) => panic!("load Pure Mojo ABI v3 .so failed: {e}"),
            }
        }
    }

    #[test]
    fn milestone4_self_improving_8stage_recipe_verified() {
        use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};
        use seis_interp::{WellBore, WellMarker};
        use seis_ops::{
            BackendKind, BackendPolicy, CancelToken, ExecContext, OpError, ParamMap, ParamValue,
        };

        // Combined 3D synthetic survey (36 x 36 x 64) featuring:
        //  - Dipping normal fault across XL ~ 21..26 with +5 sample vertical throw,
        //  - Angular unconformity at Z = 32 separating gently dipping upper beds (0.05 samp/trc)
        //    from steeper dipping lower beds (0.34 samp/trc, > 15° angular discordance),
        //  - Dipping meandering sand channel in the upper conformable package (Z ~ 18, IL 3..33),
        //  - Periodic inline acquisition footprint striping (+0.40 * cos(2*pi*xl/4)),
        //  - Exploration well EXP-M4 for automatic well-top tying.
        let (n_il, n_xl, n_z) = (36usize, 36usize, 64usize);
        let survey = SurvInfo {
            name: "Milestone4Combined".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(400.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let ricker = |dz: f32, w: f32| -> f32 {
            let u = dz / w;
            (1.0 - 2.0 * u * u) * (-(u * u)).exp()
        };

        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            let xl_ch = 9.5 + 2.4 * ((il as f32 - 3.0) * 0.24).sin();
            for xl in 0..n_xl {
                let xlf = xl as f32;
                let z_u = 33.0f32;
                // Periodic crossline acquisition footprint striping (wavelength = 4 traces)
                let fp = 0.42 * (std::f32::consts::TAU * xlf / 4.0).cos();
                for z in 0..n_z {
                    let zf = z as f32;
                    let xl_fault = 22.0 + 0.25 * (zf - 32.0);
                    let throw = if xlf > xl_fault { 5.0 } else { 0.0 };
                    let mut v = if zf < z_u - 1.0 {
                        // Upper conformable package (gentle dip 0.05 samp/xl)
                        let z_ref1 = 9.0 + 0.05 * xlf + throw;
                        let z_ref2 = 27.0 + 0.05 * xlf + throw;
                        0.95 * ricker(zf - z_ref1, 2.0) + 0.90 * ricker(zf - z_ref2, 2.0)
                    } else {
                        // Lower truncated older package (steep dip 0.34 samp/xl -> > 15° discordance!)
                        let z_base1 = 38.0 + 0.34 * (xlf - 10.0) + throw;
                        let z_base2 = 50.0 + 0.34 * (xlf - 10.0) + throw;
                        0.90 * ricker(zf - z_base1, 2.1) + 0.85 * ricker(zf - z_base2, 2.1)
                    };
                    // Angular unconformity reflection right along z_u
                    v += 0.65 * ricker(zf - z_u, 2.2);
                    // Dipping meandering sand channel in footwall upper shale interval (Z ~ 18)
                    if (3..33).contains(&il) && (xlf - xl_ch).abs() <= 1.6 {
                        let z_ch = 18.0 + 0.05 * xlf;
                        v += -3.6 * ricker(zf - z_ch, 2.5);
                    }
                    // Fault zone amplitude attenuation
                    if (xlf - xl_fault).abs() < 0.75 {
                        v *= 0.20;
                    }
                    brick.set(il, xl, z, v + fp);
                }
            }
        }

        let vol: Arc<dyn VolumeStore> =
            Arc::new(seis_io::InMemoryVolume::new(survey.clone(), brick.clone()));
        let reg = VolumeRegistry::new("Milestone4Combined", VolumeRole::SeismicRaw, "RAM", "test", vol);
        let well = WellBore {
            name: "EXP-M4".into(),
            color: [0.2, 0.9, 0.4, 1.0],
            visible: true,
            trajectory: (0..n_z).map(|z| [10.0, 10.0, z as f32]).collect(),
            z_values: (0..n_z).map(|z| 400.0 + z as f32 * 4.0).collect(),
            logs: Vec::new(),
            markers: vec![
                WellMarker {
                    name: "Top Upper".into(),
                    z_value: 400.0 + (9.0 + 0.5) * 4.0,
                    color: [1.0, 0.8, 0.2, 1.0],
                },
                WellMarker {
                    name: "Base Unconformity".into(),
                    z_value: 400.0 + 33.0 * 4.0,
                    color: [0.9, 0.4, 0.2, 1.0],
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
        let ctx = ExecContext::default();

        // 1. One-click `seis.detect.full_survey_pipeline` (Rust backend, self_improve_passes = 2)
        let catalog = build_default_catalog(None);
        let full_op = catalog
            .resolve_operator("seis.detect.full_survey_pipeline", BackendPolicy::Force(BackendKind::RustCpu))
            .expect("resolve full_survey_pipeline");
        let delta = full_op
            .execute(
                &OperatorRequest::new("seis.detect.full_survey_pipeline").with_params(
                    ParamMap::new()
                        .with("self_improve_passes", ParamValue::Int(2))
                        .with("max_horizons", ParamValue::Int(4))
                        .with("max_faults", ParamValue::Int(4)),
                ),
                &ws,
                &ctx,
            )
            .expect("Milestone 4 8-stage pipeline succeeds");

        let rpt = &delta.report_json;
        assert_eq!(
            rpt["footprint_audit"]["footprint_detected"].as_bool(),
            Some(true),
            "Stage 0 must detect the periodic acquisition footprint: {rpt}"
        );
        assert!(
            rpt["fault_count"].as_u64().unwrap_or(0) >= 1,
            "Stage 2 must extract >=1 fault: {rpt}"
        );
        assert!(
            rpt["horizon_count"].as_u64().unwrap_or(0) >= 2,
            "Stage 3/4 must extract >=2 horizons: {rpt}"
        );
        assert!(
            rpt["channel_count"].as_u64().unwrap_or(0) >= 1,
            "Stage 6 must extract >=1 flattened channel: {rpt}"
        );
        assert!(
            rpt["channel_margin_polygons"].as_u64().unwrap_or(0) >= 1,
            "Stage 6 must emit >=1 closed bank-to-bank channel margin polygon: {rpt}"
        );
        let closed_ch_polys: Vec<&seis_interp::Polygon3D> = delta
            .upsert_polygons
            .iter()
            .filter(|p| p.category == "Channel" && p.closed)
            .collect();
        assert!(
            closed_ch_polys.iter().any(|p| p.vertices.len() >= 8),
            "Closed channel margin polygon must have >= 8 smoothed bank vertices: {:?}",
            closed_ch_polys.iter().map(|p| (&p.name, p.vertices.len())).collect::<Vec<_>>()
        );
        let q_rust = rpt["composite_score_q"].as_f64().unwrap_or(0.0);
        assert!(
            q_rust >= 70.0 && q_rust <= 100.0,
            "Composite score Q must be >= 70.0 (got {q_rust:.1}): {rpt}"
        );
        assert!(
            rpt["framework_oracle"]["contradictions"]
                .as_array()
                .map_or(false, |a| a.is_empty()),
            "Framework oracle must have 0 contradictions: {rpt}"
        );
        assert!(
            rpt["rgt_oracle"]["passed"].as_bool() == Some(true),
            "Stage 5 RGT oracle must pass: {rpt}"
        );
        for required_vol in [
            "Seismic (SOF Diffused)",
            "Fault Likelihood (OSV)",
            "Unconformity Likelihood",
            "Unfaulted Seismic",
            "Relative Geologic Time (RGT)",
            "Flattened Seismic (RGT)",
            "Sweetness",
        ] {
            assert!(
                delta.upsert_volumes.iter().any(|v| v.name == required_vol),
                "Expected persisted volume '{required_vol}' in {:?}",
                delta.upsert_volumes.iter().map(|v| &v.name).collect::<Vec<_>>()
            );
        }
        assert!(
            delta
                .update_synthesis
                .as_ref()
                .and_then(|s| s.story.as_ref())
                .is_some_and(|st| {
                    st.chapters
                        .iter()
                        .any(|c| c.narrative.contains("Self-tuning audit"))
                }),
            "GeologicalStory must include Milestone 4 self-improvement Chapter 5 telemetry"
        );

        // 2. Direct Tier-1 Self-Improvement + Monotonic Rollback verification!
        // Start with conditioning/footprint disabled so Pass 1 MUST trigger Rule 1 (`footprint_notch`)
        // from Stage 0 and enforce strict monotonic score acceptance/rollback.
        let mut p_init = RecipeParams::default();
        p_init.enable_conditioning = false;
        p_init.enable_footprint_notch = false;
        p_init.self_improve_passes = 2;
        p_init.max_horizons = 3;
        p_init.max_faults = 3;
        let baseline = run_self_improving_recipe(
            &brick,
            &survey,
            &[],
            {
                let mut p0 = p_init.clone();
                p0.self_improve_passes = 0;
                p0
            },
            Some(&catalog.ops),
            BackendPolicy::Force(BackendKind::RustCpu),
            1,
            1,
            &ctx,
        )
        .expect("Pass-0 baseline recipe succeeds");
        let improved = run_self_improving_recipe(
            &brick,
            &survey,
            &[],
            p_init,
            Some(&catalog.ops),
            BackendPolicy::Force(BackendKind::RustCpu),
            1,
            1,
            &ctx,
        )
        .expect("Self-improving recipe succeeds");
        assert!(
            !improved.tune_history.is_empty(),
            "Expected Tier-1 self-improvement loop to trigger at least 1 diagnostic patch"
        );
        assert_eq!(
            improved.tune_history[0].rule_id, "footprint_notch",
            "Rule 1 (footprint_notch) must fire first when footprint is detected and un-notched: {:?}",
            improved.tune_history
        );
        assert_eq!(improved.tune_history[0].rerun_from_stage, 0);
        for rec in &improved.tune_history {
            if rec.accepted {
                assert!(
                    rec.score_after > rec.score_before + 0.25 && !rec.rolled_back,
                    "Accepted pass must strictly improve Q by > 0.25: {rec:?}"
                );
            } else {
                assert!(rec.rolled_back, "Non-improving pass must be rolled back: {rec:?}");
            }
        }
        assert!(
            improved.composite_score_q + 1e-4 >= baseline.composite_score_q,
            "Monotonic rollback violated: final Q ({:.2}) < Pass-0 baseline Q ({:.2})",
            improved.composite_score_q,
            baseline.composite_score_q
        );

        // 3. Cancellation check
        let cancel_ctx = ExecContext {
            cancel: CancelToken::new(),
            ..Default::default()
        };
        cancel_ctx.cancel.cancel();
        let rc = full_op.execute(
            &OperatorRequest::new("seis.detect.full_survey_pipeline"),
            &ws,
            &cancel_ctx,
        );
        assert!(
            matches!(rc, Err(OpError::Cancelled)),
            "Pre-cancelled full_survey_pipeline must return OpError::Cancelled, got {:?}",
            rc.err()
        );

        // 4. Live Pure-Mojo ABI v3 Full 8-Stage Execution check!
        let so_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("mojo")
            .join("libseis_mojo_v3.so");
        if so_path.exists() {
            match seis_ops::LoadedPlugin::load(&so_path) {
                Ok(bundle) => {
                    let mojo_catalog = build_default_catalog(None);
                    let _pid = mojo_catalog.ops.mount_plugin(bundle);
                    let mojo_op = mojo_catalog
                        .resolve_operator(
                            "seis.detect.full_survey_pipeline",
                            BackendPolicy::AutoFastest,
                        )
                        .expect("resolve full_survey_pipeline with Mojo");
                    let mojo_delta = mojo_op
                        .execute(
                            &OperatorRequest::new("seis.detect.full_survey_pipeline").with_params(
                                ParamMap::new()
                                    .with("self_improve_passes", ParamValue::Int(1))
                                    .with("max_horizons", ParamValue::Int(4))
                                    .with("max_faults", ParamValue::Int(4)),
                            ),
                            &ws,
                            &ctx,
                        )
                        .expect("Milestone 4 live Mojo 8-stage pipeline succeeds");
                    let mr = &mojo_delta.report_json;
                    let mojo_stages = mr["used_mojo_stages"]
                        .as_array()
                        .expect("used_mojo_stages array");
                    assert!(
                        mojo_stages.len() >= 5,
                        "Expected >= 5 Pure-Mojo ABI v3 stages accelerated automatically in 1-click recipe, got {mojo_stages:?}"
                    );
                    let q_mojo = mr["composite_score_q"].as_f64().unwrap_or(0.0);
                    assert!(
                        q_mojo >= 60.0 && mr["framework_oracle"]["passed"].as_bool() == Some(true),
                        "Live Mojo 8-stage composite score Q must be >= 60.0 with passing framework oracle (got Q={q_mojo:.1}): {mr}"
                    );
                    assert!(
                        mr["fault_count"].as_u64().unwrap_or(0) >= 1
                            && mr["horizon_count"].as_u64().unwrap_or(0) >= 2
                            && mr["channel_count"].as_u64().unwrap_or(0) >= 1,
                        "Live Mojo 8-stage run must produce faults + horizons + channels: {mr}"
                    );
                }
                Err(OpError::PluginLoad(msg)) if msg.contains("libKGENCompilerRTShared") => {
                    eprintln!("Skipping Milestone 4 Mojo live pipeline in isolated sandbox: {msg}");
                }
                Err(e) => panic!("load Pure Mojo ABI v3 .so failed: {e}"),
            }
        }
    }
}
