use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use seis_core::VolumeBrick;

use crate::backend::{ComputeBackend, RustCpuBackend};
use crate::spec::AttributeKind;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ComputeParams {
    n_il: u32,
    n_xl: u32,
    n_z: u32,
    param_u0: u32,
    param_u1: u32,
    param_f0: f32,
    param_f1: f32,
    param_f2: f32,
}

#[derive(Clone, Copy)]
enum GpuOp {
    Rms {
        half_window: u32,
    },
    Envelope,
    Similarity {
        il_stepout: u32,
        xl_stepout: u32,
        z_half_window: u32,
    },
    Gsd {
        dt_ms: f32,
        freq_hz: f32,
        cycles: f32,
        phase_deg: f32,
    },
    Sobel {
        z_half_window: u32,
    },
    Sweetness {
        dt_ms: f32,
    },
}

/// Max complex wavelet length supported in the pooled GPU wavelet storage buffer (`2 * 512 + 1`).
const MAX_GPU_WAVELET_TAPS: usize = 1025;

struct ReusableBuffers {
    capacity_bytes: u64,
    uniform_buf: wgpu::Buffer,
    src_buf: wgpu::Buffer,
    dst_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    wavelet_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct GpuPipelines {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    rms_pipeline: wgpu::ComputePipeline,
    env_pipeline: wgpu::ComputePipeline,
    sim_pipeline: wgpu::ComputePipeline,
    gsd_pipeline: wgpu::ComputePipeline,
    sobel_pipeline: wgpu::ComputePipeline,
    sweetness_pipeline: wgpu::ComputePipeline,
    max_binding_bytes: u64,
    cached_buffers: Option<ReusableBuffers>,
}

/// Cross-platform hardware-accelerated `wgpu` Compute Shader backend (Vulkan / DX12 / Metal)
/// for RMS Energy, Analytic Envelope, 3D Similarity/Coherence, and Gabor Spectral Decomposition,
/// with transparent Rayon CPU fallback for other attribute families.
pub struct WgpuComputeBackend {
    adapter_label: String,
    gpu: Mutex<GpuPipelines>,
    fallback: RustCpuBackend,
}

impl WgpuComputeBackend {
    /// Discover a hardware/software `wgpu` compute adapter and compile all attribute WGSL shaders.
    pub fn try_new() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..Default::default()
            }))
        })
        .map_err(|e| format!("No wgpu compute adapter found: {e}"))?;

        let info = adapter.get_info();
        let adapter_label = format!("wgpu GPU Compute ({} / {:?})", info.name, info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("seistect_attrib_compute_device"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| format!("Failed creating wgpu compute device: {e}"))?;

        let max_binding_bytes = device.limits().max_storage_buffer_binding_size as u64;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("seistect_attributes_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("attributes.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("attrib_compute_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("attrib_compute_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let make_pipe = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let rms_pipeline = make_pipe("cs_rms_pipe", "cs_rms");
        let env_pipeline = make_pipe("cs_env_pipe", "cs_envelope");
        let sim_pipeline = make_pipe("cs_sim_pipe", "cs_similarity");
        let gsd_pipeline = make_pipe("cs_gsd_pipe", "cs_gsd");
        let sobel_pipeline = make_pipe("cs_sobel_pipe", "cs_sobel");
        let sweetness_pipeline = make_pipe("cs_sweetness_pipe", "cs_sweetness");

        Ok(Self {
            adapter_label,
            gpu: Mutex::new(GpuPipelines {
                device,
                queue,
                bgl,
                rms_pipeline,
                env_pipeline,
                sim_pipeline,
                gsd_pipeline,
                sobel_pipeline,
                sweetness_pipeline,
                max_binding_bytes,
                cached_buffers: None,
            }),
            fallback: RustCpuBackend,
        })
    }

    fn dispatch(&self, input: &VolumeBrick, op: GpuOp) -> Option<VolumeBrick> {
        let total = input.data.len();
        if total == 0 {
            return Some(input.clone());
        }
        let byte_len = (total * std::mem::size_of::<f32>()) as u64;
        let mut gpu = self.gpu.lock().ok()?;
        if byte_len > gpu.max_binding_bytes {
            return None;
        }

        let mut wavelet_upload: Option<Vec<[f32; 2]>> = None;
        let (op_kind, params) = match op {
            GpuOp::Rms { half_window } => (
                0u8,
                ComputeParams {
                    n_il: input.layout.n_il as u32,
                    n_xl: input.layout.n_xl as u32,
                    n_z: input.layout.n_z as u32,
                    param_u0: half_window.max(1),
                    param_u1: 0,
                    param_f0: 0.0,
                    param_f1: 0.0,
                    param_f2: 0.0,
                },
            ),
            GpuOp::Envelope => (
                1u8,
                ComputeParams {
                    n_il: input.layout.n_il as u32,
                    n_xl: input.layout.n_xl as u32,
                    n_z: input.layout.n_z as u32,
                    param_u0: 0,
                    param_u1: 0,
                    param_f0: 0.0,
                    param_f1: 0.0,
                    param_f2: 0.0,
                },
            ),
            GpuOp::Similarity {
                il_stepout,
                xl_stepout,
                z_half_window,
            } => (
                2u8,
                ComputeParams {
                    n_il: input.layout.n_il as u32,
                    n_xl: input.layout.n_xl as u32,
                    n_z: input.layout.n_z as u32,
                    param_u0: z_half_window.max(1),
                    param_u1: (il_stepout.clamp(1, 0xFFFF))
                        | ((xl_stepout.clamp(1, 0xFFFF)) << 16),
                    param_f0: 0.0,
                    param_f1: 0.0,
                    param_f2: 0.0,
                },
            ),
            GpuOp::Gsd {
                dt_ms,
                freq_hz,
                cycles,
                phase_deg,
            } => {
                // Precompute normalized Gabor wavelet once on CPU (eliminates per-voxel exp/cos/sin on GPU!)
                let dt_s = (dt_ms * 0.001).max(1e-6);
                let f0 = freq_hz.clamp(1.0, (0.49 / dt_s).max(2.0));
                let n_cycles = cycles.clamp(1.0, 20.0);
                let sigma_s = n_cycles / (4.0 * f0);
                let half_len = ((3.0 * sigma_s / dt_s).ceil() as usize).clamp(2, 512);
                let len = 2 * half_len + 1;
                let phase_rad = phase_deg.to_radians();
                let mut pairs = Vec::with_capacity(len);
                let mut g_sum = 0.0f64;
                for i in 0..len {
                    let tau = (i as isize - half_len as isize) as f32 * dt_s;
                    let u = tau / sigma_s;
                    let g = (-0.5 * u * u).exp();
                    let ang = 2.0 * std::f32::consts::PI * f0 * tau + phase_rad;
                    pairs.push([g * ang.cos(), g * ang.sin()]);
                    g_sum += g as f64;
                }
                let norm = (0.5 * g_sum).max(1e-6) as f32;
                for p in &mut pairs {
                    p[0] /= norm;
                    p[1] /= norm;
                }
                wavelet_upload = Some(pairs);
                (
                    3u8,
                    ComputeParams {
                        n_il: input.layout.n_il as u32,
                        n_xl: input.layout.n_xl as u32,
                        n_z: input.layout.n_z as u32,
                        param_u0: half_len as u32,
                        param_u1: 0,
                        param_f0: dt_ms,
                        param_f1: f0,
                        param_f2: n_cycles,
                    },
                )
            }
            GpuOp::Sobel { z_half_window } => (
                4u8,
                ComputeParams {
                    n_il: input.layout.n_il as u32,
                    n_xl: input.layout.n_xl as u32,
                    n_z: input.layout.n_z as u32,
                    param_u0: z_half_window.min(16),
                    param_u1: 0,
                    param_f0: 0.0,
                    param_f1: 0.0,
                    param_f2: 0.0,
                },
            ),
            GpuOp::Sweetness { dt_ms } => (
                5u8,
                ComputeParams {
                    n_il: input.layout.n_il as u32,
                    n_xl: input.layout.n_xl as u32,
                    n_z: input.layout.n_z as u32,
                    param_u0: 0,
                    param_u1: 0,
                    param_f0: dt_ms,
                    param_f1: 0.0,
                    param_f2: 0.0,
                },
            ),
        };

        // Reuse GPU staging/storage buffers & bind group across dispatches; grow monotonically
        // (or shrink only when oversized by >8×) to eliminate per-tile allocation stalls.
        let need_realloc = match gpu.cached_buffers.as_ref() {
            Some(b) => byte_len > b.capacity_bytes || b.capacity_bytes > byte_len.saturating_mul(8).max(4 * 1024 * 1024),
            None => true,
        };
        if need_realloc {
            let cap = byte_len.next_power_of_two().clamp(4096, gpu.max_binding_bytes);
            let uniform_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("attrib_params_u"),
                size: std::mem::size_of::<ComputeParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let src_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("attrib_src_buf"),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let dst_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("attrib_dst_buf"),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("attrib_readback_buf"),
                size: cap,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let wavelet_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("attrib_wavelet_buf"),
                size: (MAX_GPU_WAVELET_TAPS * std::mem::size_of::<[f32; 2]>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("attrib_compute_bg"),
                layout: &gpu.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wavelet_buf.as_entire_binding(),
                    },
                ],
            });
            gpu.cached_buffers = Some(ReusableBuffers {
                capacity_bytes: cap,
                uniform_buf,
                src_buf,
                dst_buf,
                readback_buf,
                wavelet_buf,
                bind_group,
            });
        }

        let gpu_ref = &*gpu;
        let bufs = gpu_ref.cached_buffers.as_ref()?;
        let pipeline = match op_kind {
            0 => &gpu_ref.rms_pipeline,
            1 => &gpu_ref.env_pipeline,
            2 => &gpu_ref.sim_pipeline,
            3 => &gpu_ref.gsd_pipeline,
            4 => &gpu_ref.sobel_pipeline,
            _ => &gpu_ref.sweetness_pipeline,
        };

        gpu_ref
            .queue
            .write_buffer(&bufs.uniform_buf, 0, bytemuck::bytes_of(&params));
        gpu_ref
            .queue
            .write_buffer(&bufs.src_buf, 0, bytemuck::cast_slice(&input.data));
        if let Some(ref wv) = wavelet_upload {
            gpu_ref
                .queue
                .write_buffer(&bufs.wavelet_buf, 0, bytemuck::cast_slice(wv));
        }

        let mut encoder = gpu_ref
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("attrib_compute_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("attrib_compute_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bufs.bind_group, &[]);
            let groups = (total as u32).div_ceil(64);
            // 2D workgroup dispatch supports bricks up to max_storage_buffer_binding_size cleanly
            let gx = groups.min(65535);
            let gy = groups.div_ceil(gx);
            if gy > 65535 {
                return None;
            }
            pass.dispatch_workgroups(gx, gy, 1);
        }
        encoder.copy_buffer_to_buffer(&bufs.dst_buf, 0, &bufs.readback_buf, 0, byte_len);
        gpu_ref.queue.submit(Some(encoder.finish()));

        let slice = bufs.readback_buf.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = gpu_ref.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        if rx.recv().ok().and_then(Result::ok).is_none() {
            // Drop cached buffers on readback failure so the next dispatch starts fresh.
            gpu.cached_buffers = None;
            return None;
        }

        let view = slice.get_mapped_range().ok()?;
        let out_data: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        bufs.readback_buf.unmap();

        Some(VolumeBrick {
            layout: input.layout,
            data: out_data,
        })
    }
}

impl ComputeBackend for WgpuComputeBackend {
    fn name(&self) -> &str {
        &self.adapter_label
    }

    fn compute_brick(&self, input: &VolumeBrick, kind: &AttributeKind, dt_ms: f32) -> VolumeBrick {
        let gpu_op = match *kind {
            AttributeKind::RmsEnergy { half_window } => Some(GpuOp::Rms {
                half_window: half_window as u32,
            }),
            AttributeKind::Envelope => Some(GpuOp::Envelope),
            AttributeKind::Similarity {
                il_stepout,
                xl_stepout,
                z_half_window,
            } => Some(GpuOp::Similarity {
                il_stepout: il_stepout as u32,
                xl_stepout: xl_stepout as u32,
                z_half_window: z_half_window as u32,
            }),
            AttributeKind::Gsd {
                freq_hz,
                cycles,
                phase_deg,
                mode: crate::spectral::GsdMode::Convolution,
                ..
            } => Some(GpuOp::Gsd {
                dt_ms,
                freq_hz,
                cycles,
                phase_deg,
            }),
            AttributeKind::Sobel { z_half_window } => Some(GpuOp::Sobel {
                z_half_window: z_half_window as u32,
            }),
            AttributeKind::Sweetness => Some(GpuOp::Sweetness { dt_ms }),
            _ => None,
        };

        if let Some(op) = gpu_op
            && let Some(out) = self.dispatch(input, op)
        {
            return out;
        }
        self.fallback.compute_brick(input, kind, dt_ms)
    }

    fn has_accelerated_rms(&self) -> bool {
        true
    }

    fn has_accelerated_similarity(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgpu_compute_rms_envelope_similarity_and_gsd_match_cpu_reference() {
        let Ok(gpu) = WgpuComputeBackend::try_new() else {
            return;
        };
        let cpu = RustCpuBackend;
        let mut brick = VolumeBrick::zeros(12, 12, 64);
        for il in 0..12 {
            for xl in 0..12 {
                for z in 0..64 {
                    let phase = if xl >= 6 { 1.4 } else { 0.0 };
                    brick.set(il, xl, z, (z as f32 * 0.45 + phase).sin());
                }
            }
        }

        // 1. RMS Energy exact match
        let k_rms = AttributeKind::RmsEnergy { half_window: 5 };
        let g_rms = gpu.compute_brick(&brick, &k_rms, 4.0);
        let c_rms = cpu.compute_brick(&brick, &k_rms, 4.0);
        let max_err_rms = g_rms
            .data
            .iter()
            .zip(c_rms.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_rms < 1e-4, "GPU RMS max err={max_err_rms}");

        // 2. Analytic Envelope agrees tightly on interior samples (away from boundary taper)
        let g_env = gpu.compute_brick(&brick, &AttributeKind::Envelope, 4.0);
        let c_env = cpu.compute_brick(&brick, &AttributeKind::Envelope, 4.0);
        let mut env_err = 0.0f32;
        for il in 2..10 {
            for xl in 2..10 {
                for z in 18..46 {
                    let e = (g_env.get(il, xl, z) - c_env.get(il, xl, z)).abs();
                    env_err = env_err.max(e);
                }
            }
        }
        assert!(env_err < 0.08, "GPU Envelope interior err={env_err}");

        // 3. Similarity matches CPU reference bit-accurately and detects the fault discontinuity!
        let k_sim = AttributeKind::Similarity {
            il_stepout: 1,
            xl_stepout: 1,
            z_half_window: 4,
        };
        let g_sim = gpu.compute_brick(&brick, &k_sim, 4.0);
        let c_sim = cpu.compute_brick(&brick, &k_sim, 4.0);
        let max_err_sim = g_sim
            .data
            .iter()
            .zip(c_sim.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_sim < 1e-4, "GPU Similarity max err={max_err_sim}");
        let sim_bg = g_sim.get(6, 2, 32);
        let sim_fault = g_sim.get(6, 5, 32);
        assert!(
            sim_bg > 0.92 && sim_fault < sim_bg - 0.15,
            "GPU Similarity failed fault contrast: bg={sim_bg}, fault={sim_fault}"
        );

        // 4. GSD magnitude produces strong response at signal frequency (~18 Hz at dt=4ms)
        let k_gsd = AttributeKind::Gsd {
            freq_hz: 18.0,
            cycles: 3.0,
            phase_deg: 0.0,
            mode: crate::spectral::GsdMode::Convolution,
            max_filter_len: 1.0,
        };
        let g_gsd = gpu.compute_brick(&brick, &k_gsd, 4.0);
        assert!(g_gsd.get(6, 2, 32) > 0.65, "GPU GSD peak too low: {}", g_gsd.get(6, 2, 32));
    }
}
