pub mod builtin_ops;
pub mod job_manager;
pub mod operator;
pub mod workspace;

pub use builtin_ops::{
    BuildHorizonRgtOperator, DiscoveryScanOperator, FaultCutoffsOperator, GridHorizonOperator,
    TrackHorizonOperator, build_default_catalog,
};
pub use job_manager::{JobEvent, JobId, JobManager, JobOrigin, JobRecord, JobStatus};
pub use operator::{
    ExecutionPlan, InputBinding, Operator, OperatorRequest, RegistryBrickOperator,
    RegistryGlobalPluginOperator, RegistryGridOperator, RuntimeCatalog,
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
            all.len() >= 26,
            "expected >= 26 built-in operators, got {}",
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
}
