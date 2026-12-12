use std::collections::HashMap;

use seis_core::VolumeBrick;
use serde::{Deserialize, Serialize};

use crate::dip::dip_steered_median_filter;
use crate::engine::AttributeEngine;
use crate::spec::AttributeKind;
use crate::spectral::GsdMode;

/// Serializable specification for an Attribute Compute DAG node
/// (supports multi-stage attribute pipelines and agent-authored graphs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DagOp {
    /// Reference an input volume by name from the Multi-Volume Registry.
    InputVolume { volume_name: String },
    /// Apply a built-in seismic attribute (`Envelope`, `Bandpass`, `RmsEnergy`, `Similarity`, etc.).
    Envelope { input: usize },
    InstantaneousPhase { input: usize },
    InstantaneousFrequency { input: usize },
    RmsEnergy { input: usize, half_window: usize },
    Bandpass {
        input: usize,
        low_hz: f32,
        high_hz: f32,
    },
    /// Generalized Spectral Decomposition at a single carrier frequency, cycle count, and phase.
    Gsd {
        input: usize,
        freq_hz: f32,
        cycles: f32,
        phase_deg: f32,
        mode: GsdMode,
        max_filter_len: f32,
    },
    Similarity {
        input: usize,
        il_stepout: usize,
        xl_stepout: usize,
        z_half_window: usize,
    },
    /// Structurally-oriented dip-steered median noise filter.
    DipSteeredMedian {
        seismic: usize,
        dip_il: usize,
        dip_xl: usize,
        radius_xy: usize,
    },
    /// Point-wise linear combination `weight_a * A + weight_b * B` (difference / residual / sweetness math).
    LinearCombine {
        a: usize,
        b: usize,
        weight_a: f32,
        weight_b: f32,
    },
    /// Ratio `A / (|B| + eps)` (e.g., Sweetness = Envelope / sqrt(|InstFreq| + eps)).
    Sweetness {
        envelope: usize,
        inst_freq: usize,
    },
}

/// Directed acyclic compute graph of chained seismic attribute operators.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttributeDag {
    pub name: String,
    pub nodes: Vec<DagOp>,
    pub output_node: usize,
}

/// 3-band spectral decomposition envelope result for RGB geomorphology blending.
#[derive(Debug, Clone)]
pub struct SpectralRgbResult {
    pub low_band: VolumeBrick,
    pub mid_band: VolumeBrick,
    pub high_band: VolumeBrick,
    pub bands_hz: [(f32, f32); 3],
}

impl AttributeDag {
    /// Execute the DAG topologically and return all intermediate + final `VolumeBrick`s.
    pub fn execute(
        &self,
        inputs: &HashMap<String, &VolumeBrick>,
        dt_ms: f32,
        engine: &mut AttributeEngine,
    ) -> Result<VolumeBrick, String> {
        if self.nodes.is_empty() || self.output_node >= self.nodes.len() {
            return Err("AttributeDag has invalid output_node".into());
        }
        let mut results: Vec<VolumeBrick> = Vec::with_capacity(self.nodes.len());

        fn fetch<'a>(
            idx: usize,
            cur: usize,
            res: &'a [VolumeBrick],
        ) -> Result<&'a VolumeBrick, String> {
            if idx >= cur {
                Err(format!(
                    "DAG node {cur} references non-preceding node {idx}"
                ))
            } else {
                Ok(&res[idx])
            }
        }

        for (i, op) in self.nodes.iter().enumerate() {
            let brick = match op {
                DagOp::InputVolume { volume_name } => inputs
                    .get(volume_name)
                    .copied()
                    .ok_or_else(|| format!("Input volume '{volume_name}' not found"))?
                    .clone(),
                DagOp::Envelope { input } => {
                    let src = fetch(*input, i, &results)?;
                    engine
                        .compute_full_brick(src, &AttributeKind::Envelope, dt_ms)
                        .0
                }
                DagOp::InstantaneousPhase { input } => {
                    let src = fetch(*input, i, &results)?;
                    engine
                        .compute_full_brick(src, &AttributeKind::InstantaneousPhase, dt_ms)
                        .0
                }
                DagOp::InstantaneousFrequency { input } => {
                    let src = fetch(*input, i, &results)?;
                    engine
                        .compute_full_brick(src, &AttributeKind::InstantaneousFrequency, dt_ms)
                        .0
                }
                DagOp::RmsEnergy { input, half_window } => {
                    let src = fetch(*input, i, &results)?;
                    engine
                        .compute_full_brick(
                            src,
                            &AttributeKind::RmsEnergy {
                                half_window: *half_window,
                            },
                            dt_ms,
                        )
                        .0
                }
                DagOp::Bandpass {
                    input,
                    low_hz,
                    high_hz,
                } => {
                    let src = fetch(*input, i, &results)?;
                    engine
                        .compute_full_brick(
                            src,
                            &AttributeKind::Bandpass {
                                low_hz: *low_hz,
                                high_hz: *high_hz,
                            },
                            dt_ms,
                        )
                        .0
                }
                DagOp::Gsd {
                    input,
                    freq_hz,
                    cycles,
                    phase_deg,
                    mode,
                    max_filter_len,
                } => {
                    let src = fetch(*input, i, &results)?;
                    engine
                        .compute_full_brick(
                            src,
                            &AttributeKind::Gsd {
                                freq_hz: *freq_hz,
                                cycles: *cycles,
                                phase_deg: *phase_deg,
                                mode: *mode,
                                max_filter_len: *max_filter_len,
                            },
                            dt_ms,
                        )
                        .0
                }
                DagOp::Similarity {
                    input,
                    il_stepout,
                    xl_stepout,
                    z_half_window,
                } => {
                    let src = fetch(*input, i, &results)?;
                    engine
                        .compute_full_brick(
                            src,
                            &AttributeKind::Similarity {
                                il_stepout: *il_stepout,
                                xl_stepout: *xl_stepout,
                                z_half_window: *z_half_window,
                            },
                            dt_ms,
                        )
                        .0
                }
                DagOp::DipSteeredMedian {
                    seismic,
                    dip_il,
                    dip_xl,
                    radius_xy,
                } => {
                    let s = fetch(*seismic, i, &results)?;
                    let dil = fetch(*dip_il, i, &results)?;
                    let dxl = fetch(*dip_xl, i, &results)?;
                    dip_steered_median_filter(s, dil, dxl, *radius_xy)
                }
                DagOp::LinearCombine {
                    a,
                    b,
                    weight_a,
                    weight_b,
                } => {
                    let ba = fetch(*a, i, &results)?;
                    let bb = fetch(*b, i, &results)?;
                    if ba.layout != bb.layout {
                        return Err("LinearCombine layout mismatch".into());
                    }
                    let mut out = VolumeBrick::zeros(ba.layout.n_il, ba.layout.n_xl, ba.layout.n_z);
                    for ((d, &va), &vb) in out
                        .data
                        .iter_mut()
                        .zip(ba.data.iter())
                        .zip(bb.data.iter())
                    {
                        *d = va * weight_a + vb * weight_b;
                    }
                    out
                }
                DagOp::Sweetness {
                    envelope,
                    inst_freq,
                } => {
                    let env = fetch(*envelope, i, &results)?;
                    let frq = fetch(*inst_freq, i, &results)?;
                    if env.layout != frq.layout {
                        return Err("Sweetness layout mismatch".into());
                    }
                    let mut out =
                        VolumeBrick::zeros(env.layout.n_il, env.layout.n_xl, env.layout.n_z);
                    for ((d, &e), &f) in out
                        .data
                        .iter_mut()
                        .zip(env.data.iter())
                        .zip(frq.data.iter())
                    {
                        *d = e / (f.abs().max(2.0).sqrt());
                    }
                    out
                }
            };
            results.push(brick);
        }

        Ok(results.swap_remove(self.output_node))
    }

    /// Standard Sweetness pipeline: `Envelope(Raw) / sqrt(|InstantaneousFreq(Raw)|)`
    /// — highlights gas-charged bright spots & sand-rich channels.
    pub fn preset_sweetness(volume_name: impl Into<String>) -> Self {
        Self {
            name: "Sweetness (Envelope / sqrt|Freq|)".into(),
            nodes: vec![
                DagOp::InputVolume {
                    volume_name: volume_name.into(),
                },
                DagOp::Envelope { input: 0 },
                DagOp::InstantaneousFrequency { input: 0 },
                DagOp::Sweetness {
                    envelope: 1,
                    inst_freq: 2,
                },
            ],
            output_node: 3,
        }
    }
}

/// Compute 3-frequency Generalized Spectral Decomposition (GSD) volumes for RGB geomorphology
/// blending with explicit control over carrier cycles, phase rotation, and correlation sharpening.
pub fn compute_gsd_rgb_with_backend(
    input: &VolumeBrick,
    dt_ms: f32,
    freqs_hz: [f32; 3],
    cycles: f32,
    phase_deg: f32,
    mode: GsdMode,
    max_filter_len: f32,
    backend: &dyn crate::backend::ComputeBackend,
) -> SpectralRgbResult {
    let run_freq = |freq_hz: f32| -> VolumeBrick {
        backend.compute_brick(
            input,
            &AttributeKind::Gsd {
                freq_hz,
                cycles,
                phase_deg,
                mode,
                max_filter_len,
            },
            dt_ms,
        )
    };
    let low_band = run_freq(freqs_hz[0]);
    let mid_band = run_freq(freqs_hz[1]);
    let high_band = run_freq(freqs_hz[2]);
    let half_w = (freqs_hz[0] * 0.15).max(2.0);
    SpectralRgbResult {
        low_band,
        mid_band,
        high_band,
        bands_hz: [
            (freqs_hz[0] - half_w, freqs_hz[0] + half_w),
            (freqs_hz[1] - half_w, freqs_hz[1] + half_w),
            (freqs_hz[2] - half_w, freqs_hz[2] + half_w),
        ],
    }
}

/// Compute 3-frequency Generalized Spectral Decomposition (GSD) volumes for RGB geomorphology
/// blending with explicit control over carrier cycles, phase rotation, and correlation sharpening.
pub fn compute_gsd_rgb(
    input: &VolumeBrick,
    dt_ms: f32,
    freqs_hz: [f32; 3],
    cycles: f32,
    phase_deg: f32,
    mode: GsdMode,
    max_filter_len: f32,
    engine: &mut AttributeEngine,
) -> SpectralRgbResult {
    let backend = engine.backend_arc();
    compute_gsd_rgb_with_backend(
        input,
        dt_ms,
        freqs_hz,
        cycles,
        phase_deg,
        mode,
        max_filter_len,
        backend.as_ref(),
    )
}

/// Compute 3-band Spectral Decomposition envelopes (e.g., Red = 12–22 Hz, Green = 22–38 Hz, Blue = 38–60 Hz)
/// for RGB channel/geomorphology blending.
pub fn compute_spectral_rgb(
    input: &VolumeBrick,
    dt_ms: f32,
    bands_hz: [(f32, f32); 3],
    engine: &mut AttributeEngine,
) -> SpectralRgbResult {
    let mut run_band = |(lo, hi): (f32, f32)| -> VolumeBrick {
        let bp = engine
            .compute_full_brick(
                input,
                &AttributeKind::Bandpass {
                    low_hz: lo,
                    high_hz: hi,
                },
                dt_ms,
            )
            .0;
        engine
            .compute_full_brick(&bp, &AttributeKind::Envelope, dt_ms)
            .0
    };
    let low_band = run_band(bands_hz[0]);
    let mid_band = run_band(bands_hz[1]);
    let high_band = run_band(bands_hz[2]);
    SpectralRgbResult {
        low_band,
        mid_band,
        high_band,
        bands_hz,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweetness_dag_and_spectral_rgb_execute() {
        let mut brick = VolumeBrick::zeros(6, 6, 32);
        for il in 0..6 {
            for xl in 0..6 {
                for z in 0..32 {
                    brick.set(il, xl, z, (z as f32 * 0.5).sin());
                }
            }
        }
        let mut engine = AttributeEngine::default();
        let dag = AttributeDag::preset_sweetness("raw");
        let mut map = HashMap::new();
        map.insert("raw".to_string(), &brick);
        let sweet = dag.execute(&map, 4.0, &mut engine).expect("dag runs");
        assert_eq!(sweet.layout, brick.layout);
        assert!(sweet.data.iter().all(|v| v.is_finite() && *v >= 0.0));

        let rgb = compute_spectral_rgb(&brick, 4.0, [(8.0, 20.0), (20.0, 38.0), (38.0, 65.0)], &mut engine);
        assert_eq!(rgb.low_band.layout, brick.layout);
        assert!(rgb.mid_band.data.iter().all(|v| v.is_finite()));
    }
}
