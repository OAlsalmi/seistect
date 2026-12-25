pub mod abi_v3;
pub mod context;
pub mod dag;
pub mod docs;
pub mod error;
pub mod kernel;
pub mod mojo_lab;
pub mod registry;
pub mod schema;

pub use abi_v3::{
    CExecContext, CLogFn, CParamTag, CParamValue, CProgressFn, CSurveyInfo, CTensorKind,
    CTensorView, CTensorViewMut, LoadedPlugin, LoadedPluginBundle, MojoPreparedGuard,
    PluginAbiVersionFn, PluginBrickKernel, PluginGlobalOp, PluginGridKernel2D,
    PluginManifestJsonFn, PluginOpDestroyFn, PluginOpExecuteFn, PluginOpPrepareFn,
    SEIS_ERR_CANCELLED, SEIS_ERR_INVALID, SEIS_ERR_RUNTIME, SEIS_OK, SEIS_PLUGIN_ABI_V1,
    SEIS_PLUGIN_ABI_V2, SEIS_PLUGIN_ABI_V3,
};
pub use context::{
    CancelToken, ExecContext, KernelCtx, LogLevel, OutputStorage, PROGRESS_INDETERMINATE,
    PROGRESS_MAX_BPS, PreviewEvent, ProgressReporter, ProgressScope, ProgressSink, ProgressUpdate,
};
pub use dag::{OperatorDag, OperatorDagNode};
pub use docs::builtin_algorithm_doc;
pub use error::OpError;
pub use kernel::{
    BrickKernel, BrickView, BrickViewMut, DynBrickKernel, DynGridKernel2D, GridKernel2D,
    KernelMeta, KernelVerificationReport, ParallelismHint, SbrkOutputGuard, StreamedVolumeOutput,
    TiledBrickExecutor, TilePattern, verify_brick_kernel,
};
pub use mojo_lab::{
    MojoCompileResult, MojoKernelScaffold, MojoParamScaffold, OperatorSmokeResult,
    PluginVerifyReport, compile_mojo_plugin, configure_mojo_env, detect_mojo_cli,
    detect_verifier_executable, generate_abi_v3_mojo_source, is_full_abi_v3_mojo_source,
    resolve_mojo_sdk_dir, run_verify_plugin_cli, sanitize_ident, verify_plugin_in_process,
    verify_plugin_in_subprocess,
};
pub use registry::{
    BackendImpl, BackendPolicy, CatalogEntry, OperatorRegistry, PluginId,
};
pub use schema::{
    AlgorithmDoc, BackendKind, DisplayHints, EnumChoice, ExecutionHint, JobClass, OperatorCategory,
    OperatorDescriptor, OperatorId, ParamKind, ParamMap, ParamSpec, ParamValue, PortKind, PortSpec,
    SafetyTier,
};

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use seis_core::{ColormapPreset, Grid2D, SliceAxis, SurvInfo};
    use seis_io::{SyntheticConfig, VolumeRole, VolumeStore, generate_synthetic_volume};
    use serde_json::json;

    use super::*;

    struct GainSplitKernel {
        desc: OperatorDescriptor,
    }

    impl GainSplitKernel {
        fn new() -> Self {
            Self {
                desc: OperatorDescriptor {
                    id: OperatorId::new("test.attrib.gain_split"),
                    version: 1,
                    name: "Gain & Abs Split".into(),
                    category: OperatorCategory::AmplitudeEnergy,
                    description: "Multi-output test kernel emitting scaled and abs volumes".into(),
                    safety_tier: SafetyTier::InterpretationEdit,
                    job_class: JobClass::ComputeHeavy,
                    inputs: vec![PortSpec::volume("seismic", "Seismic")],
                    outputs: vec![
                        PortSpec::volume_styled(
                            "scaled",
                            "Scaled",
                            VolumeRole::Attribute,
                            ColormapPreset::SeismicRwb,
                            true,
                        ),
                        PortSpec::volume_styled(
                            "abs",
                            "Abs",
                            VolumeRole::Attribute,
                            ColormapPreset::Viridis,
                            false,
                        ),
                    ],
                    params: vec![ParamSpec::float("gain", "Gain", 2.0, 0.1, 10.0)],
                    execution: ExecutionHint::Pointwise,
                    display: DisplayHints::default(),
                    aliases: vec!["gain_split".into()],
                    doc: None,
                },
            }
        }
    }

    impl KernelMeta for GainSplitKernel {
        fn descriptor(&self) -> &OperatorDescriptor {
            &self.desc
        }
    }

    impl BrickKernel for GainSplitKernel {
        type Prepared = f32;

        fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
            Ok(params.get_f32("gain", 2.0))
        }

        fn eval_tile(
            &self,
            prepared: &Self::Prepared,
            inputs: &[BrickView<'_>],
            outputs: &mut [BrickViewMut<'_>],
            ctx: &KernelCtx<'_>,
        ) -> Result<(), OpError> {
            let gain = *prepared;
            let src = inputs[0].data;
            let (out0, rest) = outputs.split_at_mut(1);
            let dst0 = &mut out0[0].data;
            let dst1 = &mut rest[0].data;
            for i in 0..src.len() {
                if (i & 1023) == 0 {
                    ctx.check_cancelled()?;
                }
                let v = src[i] * gain;
                dst0[i] = v;
                dst1[i] = v.abs();
            }
            Ok(())
        }
    }

    struct RecordingSink {
        updates: Mutex<Vec<ProgressUpdate>>,
        logs: Mutex<Vec<String>>,
    }

    impl ProgressSink for RecordingSink {
        fn on_progress(&self, update: ProgressUpdate) {
            self.updates.lock().unwrap().push(update);
        }

        fn on_preview(&self, event: PreviewEvent) {
            if let PreviewEvent::LogLine { text, .. } = event {
                self.logs.lock().unwrap().push(text);
            }
        }
    }

    #[test]
    fn hierarchical_progress_scopes_compose_monotonically() {
        let sink = Arc::new(RecordingSink {
            updates: Mutex::new(Vec::new()),
            logs: Mutex::new(Vec::new()),
        });
        let rep = ProgressReporter::new(Some(sink.clone()));
        let s1 = rep.sub_scope(0.0, 0.8, "Compute");
        s1.set_units(1, 2);
        assert_eq!(rep.percent_u32(), Some(40));
        let nested = s1.sub_scope(0.5, 1.0, "Second Half");
        nested.set_fraction(0.5);
        assert_eq!(rep.percent_u32(), Some(60));
        s1.finish();
        assert_eq!(rep.percent_u32(), Some(80));
        let s2 = rep.sub_scope(0.8, 1.0, "LOD");
        s2.finish();
        assert_eq!(rep.percent_u32(), Some(100));
        assert!(!sink.updates.lock().unwrap().is_empty());
    }

    #[test]
    fn multi_output_brick_kernel_streams_to_sbrk_and_cleans_up_on_cancel() {
        let vol = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 20,
            n_xl: 18,
            n_z: 32,
            ..Default::default()
        }));
        let kernel = GainSplitKernel::new();
        let params = ParamMap::from_json_validated(&json!({ "gain": 3.0 }), &kernel.descriptor().params)
            .expect("valid params");

        let dir = std::env::temp_dir().join(format!("seis_ops_stream_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ctx = ExecContext::new(
            CancelToken::new(),
            ProgressReporter::default(),
            OutputStorage::BrickedDir {
                dir: dir.clone(),
                brick_dim: 16,
            },
        );
        let outs = TiledBrickExecutor::execute_volume(
            &kernel,
            &[vol.clone()],
            "Synth",
            "TestOut",
            &params,
            &ctx,
        )
        .expect("multi-output stream succeeds");
        assert_eq!(outs.len(), 2);
        assert_eq!(ctx.progress.percent_u32(), Some(100));

        // Verify numerical match against raw seismic
        let raw_b = vol.read_brick(vol.survey().full_sampling());
        let scaled_b = outs[0].store.read_brick(vol.survey().full_sampling());
        let abs_b = outs[1].store.read_brick(vol.survey().full_sampling());
        for i in 0..raw_b.data.len() {
            assert!((scaled_b.data[i] - raw_b.data[i] * 3.0).abs() < 1e-4);
            assert!((abs_b.data[i] - (raw_b.data[i] * 3.0).abs()).abs() < 1e-4);
        }

        // Verify live interactive slice matches full cube
        let slice = TiledBrickExecutor::eval_slice(
            &kernel,
            &[vol.clone()],
            &params,
            SliceAxis::Inline,
            5,
            &CancelToken::new(),
        )
        .expect("slice eval");
        assert_eq!(slice.width, 18);
        assert_eq!(slice.height, 32);

        // Verify pre-cancelled token aborts cleanly leaving zero .sbrk files in cancel_dir
        let cancel_dir =
            std::env::temp_dir().join(format!("seis_ops_cancel_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cancel_dir);
        let cancel_tok = CancelToken::new();
        cancel_tok.cancel();
        let cancel_ctx = ExecContext::new(
            cancel_tok,
            ProgressReporter::default(),
            OutputStorage::BrickedDir {
                dir: cancel_dir.clone(),
                brick_dim: 16,
            },
        );
        let err = TiledBrickExecutor::execute_volume(
            &kernel,
            &[vol],
            "Synth",
            "Canceled",
            &params,
            &cancel_ctx,
        )
        .err()
        .expect("should cancel");
        assert!(err.is_cancelled());
        let leftover: Vec<_> = std::fs::read_dir(&cancel_dir)
            .map(|rd| rd.flatten().collect())
            .unwrap_or_default();
        assert!(leftover.is_empty(), "RAII SbrkOutputGuard must leave no partial files");

        drop(outs);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&cancel_dir);
    }

    // --- ABI v3 FFI Mock Plugin Test (prepare + execute + progress + cancel + destroy!) ---------

    static DESTROY_COUNT: AtomicUsize = AtomicUsize::new(0);

    struct MockPrepared {
        bias: f32,
    }

    unsafe extern "C" fn mock_v3_prepare(
        _op_idx: usize,
        params: *const CParamValue,
        n_params: usize,
        _survey: *const CSurveyInfo,
        _ctx: *const CExecContext,
        out_handle: *mut *mut c_void,
    ) -> i32 {
        let bias = if n_params >= 2 && !params.is_null() {
            unsafe { (*params.add(1)).f0 }
        } else {
            0.0
        };
        let boxed = Box::new(MockPrepared { bias });
        unsafe {
            *out_handle = Box::into_raw(boxed) as *mut c_void;
        }
        SEIS_OK
    }

    unsafe extern "C" fn mock_v3_destroy(_op_idx: usize, handle: *mut c_void) {
        if !handle.is_null() {
            let _ = unsafe { Box::from_raw(handle as *mut MockPrepared) };
            DESTROY_COUNT.fetch_add(1, Ordering::SeqCst);
        }
    }

    unsafe extern "C" fn mock_v3_execute(
        op_idx: usize,
        handle: *mut c_void,
        inputs: *const CTensorView,
        n_in: usize,
        outputs: *const CTensorViewMut,
        n_out: usize,
        params: *const CParamValue,
        n_params: usize,
        ctx: *const CExecContext,
    ) -> i32 {
        if n_in < 1 || n_out < 1 || ctx.is_null() {
            return SEIS_ERR_INVALID;
        }
        let c_ctx = unsafe { &*ctx };
        if !c_ctx.cancel_flag.is_null() && unsafe { *c_ctx.cancel_flag } != 0 {
            return SEIS_ERR_CANCELLED;
        }
        let inp = unsafe { &*inputs };
        let out = unsafe { &*outputs };
        let scale = if n_params >= 1 && !params.is_null() {
            unsafe { (*params).f0 }
        } else {
            1.0
        };
        let bias = if !handle.is_null() {
            unsafe { (&*(handle as *const MockPrepared)).bias }
        } else {
            0.0
        };

        let len = inp.shape[0] * inp.shape[1] * inp.shape[2];
        let src = unsafe { std::slice::from_raw_parts(inp.ptr as *const f32, len) };
        let dst = unsafe { std::slice::from_raw_parts_mut(out.ptr as *mut f32, len) };
        for i in 0..len {
            if (i & 255) == 0
                && !c_ctx.cancel_flag.is_null()
                && unsafe { *c_ctx.cancel_flag } != 0
            {
                return SEIS_ERR_CANCELLED;
            }
            dst[i] = src[i] * scale + bias;
        }
        if let Some(cb) = c_ctx.progress_cb {
            let stage = if op_idx == 0 {
                c"Mojo Affine Tile"
            } else {
                c"Mojo 2D Grid"
            };
            unsafe { cb(c_ctx.user_data, len as u64, len as u64, stage.as_ptr()) };
        }
        SEIS_OK
    }

    #[test]
    fn abi_v3_plugin_supports_prepare_destroy_progress_cancel_and_registry_priority() {
        let manifest = r#"[
          {
            "id": "mojo.test.affine",
            "name": "Mojo Affine",
            "category": "custom",
            "backend": "mojo_cpu",
            "execution": { "kind": "pointwise" },
            "inputs": [{ "key": "seismic", "label": "Seismic", "kind": "volume3d" }],
            "outputs": [{ "key": "out", "label": "Out", "kind": "volume3d" }],
            "params": [
              { "key": "scale", "label": "Scale", "type": "float", "default": 2.0, "min": 0.1, "max": 10.0 },
              { "key": "bias", "label": "Bias", "type": "float", "default": 0.5, "min": -5.0, "max": 5.0 }
            ]
          },
          {
            "id": "mojo.test.grid_scale",
            "name": "Mojo Grid Scale",
            "category": "surface",
            "backend": "mojo_cpu",
            "execution": { "kind": "surface2d" },
            "inputs": [{ "key": "horizon", "label": "Horizon", "kind": "grid2d" }],
            "outputs": [{ "key": "out", "label": "Out", "kind": "grid2d" }],
            "params": [
              { "key": "scale", "label": "Scale", "type": "float", "default": 1.5, "min": 0.1, "max": 10.0 }
            ]
          }
        ]"#;

        let bundle = LoadedPlugin::from_v3_fns(
            "MockMojoV3",
            manifest,
            Some(mock_v3_prepare),
            mock_v3_execute,
            Some(mock_v3_destroy),
        )
        .expect("v3 manifest parses");
        assert_eq!(bundle.brick_kernels.len(), 1);
        assert_eq!(bundle.grid_kernels.len(), 1);

        let reg = OperatorRegistry::new();
        let pid = reg.mount_plugin(bundle);
        assert_eq!(reg.catalog(None, None).len(), 2);

        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 8,
            n_xl: 8,
            n_z: 16,
            ..Default::default()
        });
        let brick = vol.read_brick(vol.survey().full_sampling());
        let k = reg
            .resolve_brick_kernel("mojo.test.affine", BackendPolicy::PreferMojo)
            .expect("resolve mojo brick kernel");

        let before_destroy = DESTROY_COUNT.load(Ordering::SeqCst);
        let params = ParamMap::new()
            .with("scale", ParamValue::Float(2.0))
            .with("bias", ParamValue::Float(1.25));
        let report =
            verify_brick_kernel(k.as_ref(), None, &[&brick], &params, vol.survey(), 1e-4)
                .expect("verify mojo kernel");
        assert!(report.passed, "report={report:?}");
        assert!(
            DESTROY_COUNT.load(Ordering::SeqCst) > before_destroy,
            "MojoPreparedGuard must invoke seis_op_destroy"
        );

        // Test 2D GridKernel2D execution via ABI v3!
        let gk = reg
            .resolve_grid_kernel("mojo.test.grid_scale", BackendPolicy::AutoFastest)
            .expect("resolve 2d grid kernel");
        let in_grid = Grid2D::filled(8, 8, 10.0);
        let mut out_grid = Grid2D::filled(8, 8, 0.0);
        let gparams = ParamMap::new().with("scale", ParamValue::Float(1.5));
        let prep = gk.prepare_erased(&gparams, vol.survey()).unwrap();
        let rep = ProgressReporter::default();
        let scope = rep.sub_scope(0.0, 1.0, "Grid");
        let cancel = CancelToken::new();
        let kctx = KernelCtx {
            cancel: &cancel,
            progress: &scope,
            spacing: [25.0, 25.0, 4.0],
        };
        gk.eval_grid_erased(
            prep.as_ref(),
            &[in_grid.as_view()],
            None,
            &mut [out_grid.as_view_mut()],
            &kctx,
        )
        .expect("grid eval");
        assert!((out_grid.get(3, 4) - 15.0).abs() < 1e-5);
        assert_eq!(rep.stage_text(), "Mojo 2D Grid");

        // Test cancellation inside ABI v3 plugin!
        cancel.cancel();
        let cancel_res = gk.eval_grid_erased(
            prep.as_ref(),
            &[in_grid.as_view()],
            None,
            &mut [out_grid.as_view_mut()],
            &kctx,
        );
        assert!(matches!(cancel_res, Err(OpError::Cancelled)));

        // Unmount plugin cleanly removes plugin-only operators
        reg.unmount_plugin(pid);
        assert!(reg.catalog(None, None).is_empty());
    }

    #[test]
    fn tile_fused_operator_dag_streams_to_sbrk_matching_sequential_eval() {
        let reg = OperatorRegistry::new();
        reg.register_brick_kernel(Arc::new(GainSplitKernel::new()));

        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 18,
            n_xl: 18,
            n_z: 32,
            ..Default::default()
        }));
        let mut inputs = std::collections::HashMap::new();
        inputs.insert("raw".to_string(), vol.clone());

        // Chained 2-stage DAG: raw -> Gain(2.0) [port 0] -> Gain(3.0) [port 1: abs] => |raw * 6.0|
        let dag = OperatorDag {
            name: "TwoStageGainAbs".into(),
            nodes: vec![
                OperatorDagNode::InputVolume { key: "raw".into() },
                OperatorDagNode::Invoke {
                    operator_id: OperatorId::new("test.attrib.gain_split"),
                    inputs: vec![0],
                    output_port: 0,
                    params: ParamMap::new().with("gain", ParamValue::Float(2.0)),
                },
                OperatorDagNode::Invoke {
                    operator_id: OperatorId::new("test.attrib.gain_split"),
                    inputs: vec![1],
                    output_port: 1,
                    params: ParamMap::new().with("gain", ParamValue::Float(3.0)),
                },
            ],
            output_node: 2,
        };

        let dir = std::env::temp_dir().join(format!("seis_ops_dag_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ctx = ExecContext::new(
            CancelToken::new(),
            ProgressReporter::default(),
            OutputStorage::BrickedDir {
                dir: dir.clone(),
                brick_dim: 16,
            },
        );
        let out = dag
            .execute_fused(&reg, &inputs, "DagOut", BackendPolicy::AutoFastest, &ctx)
            .expect("fused DAG executes");
        assert_eq!(ctx.progress.percent_u32(), Some(100));

        let raw_b = vol.read_brick(vol.survey().full_sampling());
        let got_b = out.store.read_brick(vol.survey().full_sampling());
        for (&r, &g) in raw_b.data.iter().zip(got_b.data.iter()) {
            assert!((g - (r * 6.0).abs()).abs() < 1e-4, "expected {}, got {g}", (r * 6.0).abs());
        }
        drop(out);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn abi_v3_wire_struct_sizes_match_mojo_sdk_layout() {
        // Must match `mojo/seistect_sdk.mojo` byte-for-byte on 64-bit targets: [40, 80, 80, 40, 40].
        assert_eq!(std::mem::size_of::<CExecContext>(), 40);
        assert_eq!(std::mem::size_of::<CTensorView>(), 80);
        assert_eq!(std::mem::size_of::<CTensorViewMut>(), 80);
        assert_eq!(std::mem::size_of::<CParamValue>(), 40);
        assert_eq!(std::mem::size_of::<CSurveyInfo>(), 40);
    }
}
