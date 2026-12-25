use crate::schema::AlgorithmDoc;

fn doc(
    overview: &str,
    formula: &str,
    guide: &str,
    refs: &[&str],
) -> AlgorithmDoc {
    AlgorithmDoc {
        overview: overview.to_string(),
        formula: formula.to_string(),
        interpretation_guide: guide.to_string(),
        references: refs.iter().map(|s| (*s).to_string()).collect(),
    }
}

/// Authoritative built-in geophysical math & literature reference catalog keyed by canonical
/// `OperatorId`. Any operator (or plugin) may override this via `OperatorDescriptor.doc`.
pub fn builtin_algorithm_doc(op_id: &str) -> Option<AlgorithmDoc> {
    let entry = match op_id {
        // =========================================================================
        // AMPLITUDE, ENERGY & COMPLEX TRACE ATTRIBUTES
        // =========================================================================
        "seis.attrib.envelope" => doc(
            "Instantaneous reflection strength independent of seismic phase, computed as the magnitude of the complex analytic trace.",
            "s(t) = x(t) + i·H[x(t)]\nE(t) = √(x(t)² + H[x(t)]²)\nwhere H[·] is the 90° Hilbert transform computed via FFT.",
            "Highlights strong acoustic impedance contrasts, bright spots, gas sands, unconformities, and major sequence boundaries regardless of polarity.",
            &[
                "Taner, M. T., Koehler, F., & Sheriff, R. E. (1979). Complex seismic trace analysis. Geophysics, 44(6), 1041–1063.",
                "SEG Wiki: Seismic attributes — Complex trace attributes.",
            ],
        ),
        "seis.attrib.rms_energy" => doc(
            "Sliding-window Root-Mean-Square seismic amplitude measuring localized reflection energy.",
            "RMS(t) = √( (1 / (2W + 1)) · Σ_{k=-W}^{W} x(t + k·Δt)² )\nwhere W is half_window in samples.",
            "Sensitive to high-amplitude outliers because amplitudes are squared. Ideal on horizon slices for sand channels, bright spots, and karst.",
            &[
                "Chopra, S., & Marfurt, K. J. (2007). Seismic Attributes for Prospect Identification and Reservoir Characterization. SEG Geophysical Developments No. 11.",
            ],
        ),
        "seis.attrib.sweetness" => doc(
            "Composite Direct Hydrocarbon Indicator (DHI) combining high reflection strength with low instantaneous frequency.",
            "Sweetness(t) = E(t) / √(max(|f_inst(t)|, f_min))\nwhere E(t) is Hilbert envelope and f_inst(t) is instantaneous frequency (Hz).",
            "Gas-bearing sands and thick clean channels embedded in shale exhibit high envelope and low frequency, producing bright Sweetness anomalies.",
            &[
                "Radovich, B. J., & Oliveros, R. B. (1998). 3-D sequence interpretation of seismic instantaneous attributes from the Gorgon Field. The Leading Edge, 17(9), 1286–1293.",
                "Hart, B. S. (2008). Channel detection in 3-D seismic data using sweetness. AAPG Bulletin, 92(6), 733–742.",
            ],
        ),
        "seis.attrib.rai" => doc(
            "Band-limited cumulative integration of zero-phase seismic reflectivity approximating relative acoustic impedance (layer property).",
            "RAI(t) = Bandpass_{f_low..Nyq}( ∫ x(τ) dτ )\nApproximates ½·ln(Z(t)/Z₀) since r(t) ≈ ½·d(ln Z)/dt.",
            "Transforms interface reflections into bed/layer contrasts for interpreting porous sand packages, carbonate reefs, and unconformities without requiring well logs.",
            &[
                "Lindseth, R. O. (1979). Synthetic sonic logs — A process for stratigraphic interpretation. Geophysics, 44(1), 3–26.",
                "Chopra, S., & Marfurt, K. J. (2007). Seismic Attributes for Prospect Identification and Reservoir Characterization. SEG.",
            ],
        ),
        "seis.attrib.cosine_phase" => doc(
            "Cosine of instantaneous phase: an amplitude-independent continuity display free of ±180° phase-wrapping discontinuities.",
            "φ(t) = atan2(H[x(t)], x(t))\nC(t) = cos(φ(t)) = x(t) / √(x(t)² + H[x(t)]² + ε) ∈ [-1, +1]",
            "Acts like an ideal distortion-free AGC for structural & stratigraphic fabric. Best attribute for tracing weak reflectors, onlaps, downlaps, and pinch-outs.",
            &[
                "Taner, M. T., Koehler, F., & Sheriff, R. E. (1979). Complex seismic trace analysis. Geophysics, 44(6), 1041–1063.",
                "Barnes, A. E. (2016). Handbook of Poststack Seismic Attributes. SEG Geophysical References No. 21.",
            ],
        ),
        "seis.attrib.pseudo_relief" => doc(
            "TecVA (Amplitude Volume Technique / Pseudo-Relief): transforms seismic amplitude energy into shaded outcrop-like topographic relief.",
            "E_rms(t) = RMS_W[x(t)] − mean_trend(t)\nTecVA(t) = −H[E_rms(t)]  (−90° phase shift of localized RMS energy)",
            "Makes horizons, faults, channels, and unconformities visually pop like sunlit geological outcrops; widely used for rapid structural & stratigraphic screening.",
            &[
                "Bulhões, E. M., & Amorim, W. N. (2005). Princípio da sismocamada elementar e sua aplicação à Técnica Volume de Amplitudes (TecVA). 9th International Congress of the Brazilian Geophysical Society.",
                "Chopra, S., & Marfurt, K. J. (2007). SEG Geophysical Developments No. 11.",
            ],
        ),
        "seis.attrib.phase_rotate" => doc(
            "Constant-angle phase rotation of the analytic trace, preserving amplitude spectrum while shifting waveform symmetry.",
            "x_θ(t) = x(t)·cos(θ) − H[x(t)]·sin(θ)\nwhere θ is phase rotation in radians.",
            "Use θ = −90° (Zeng & Backus) to center symmetric reflectors inside thin sand layers (layer view), or adjust θ to match zero-phase well synthetics.",
            &[
                "Zeng, H., & Backus, M. M. (2005). Interpretive advantages of 90°-phase wavelets: Part 1 & 2. Geophysics, 70(3), C7–C24.",
            ],
        ),
        "seis.attrib.weighted_freq_bw" => doc(
            "Envelope-weighted instantaneous frequency and instantaneous bandwidth, suppressing erratic spikes in low-amplitude noise zones.",
            "f_w(t) = Σ_k E²(t+k)·f_inst(t+k) / (Σ_k E²(t+k) + ε)\nBW_inst(t) = |dE/dt| / (2π·E(t) + ε)   (smoothed by E²)",
            "Much cleaner than raw instantaneous frequency. Low weighted frequency indicates gas attenuation or thick beds; high bandwidth indicates sharp thin-bed interference.",
            &[
                "Barnes, A. E. (1993). Instantaneous spectral bandwidth and dominant frequency with applications to seismic reflection data. Geophysics, 58(3), 419–428.",
                "Taner, M. T. (2001). Seismic attributes. CSEG Recorder, 26(7), 48–56.",
            ],
        ),
        "seis.attrib.thin_bed_indicator" => doc(
            "Highlights sub-resolution thin beds and tuning zones where instantaneous frequency spikes diverge from envelope-weighted frequency.",
            "TBI(t) = f_inst(t) − f_weighted(t)\nLarge positive/negative excursions flag destructive/constructive wavelet interference.",
            "Pinpoints subtle pinch-outs, thin laminated reservoirs below λ/4 tuning thickness, and non-stationary reflection interference.",
            &[
                "Taner, M. T. (2001). Seismic attributes. CSEG Recorder, 26(7), 48–56.",
                "Barnes, A. E. (2016). Handbook of Poststack Seismic Attributes. SEG.",
            ],
        ),

        // =========================================================================
        // FREQUENCY, WAVEFORM & SPECTRAL DECOMPOSITION
        // =========================================================================
        "seis.attrib.inst_phase" => doc(
            "Instantaneous phase angle of the complex seismic trace in [−180°, +180°], measuring local wavefront position independent of amplitude.",
            "φ(t) = atan2(H[x(t)], x(t)) · (180 / π) ∈ [-180°, +180°]",
            "Sharp continuity indicator for faults, pinch-outs, and sequence boundaries; pair with Cosine of Phase if ±180° wrap lines distract the eye.",
            &[
                "Taner, M. T., Koehler, F., & Sheriff, R. E. (1979). Complex seismic trace analysis. Geophysics, 44(6), 1041–1063.",
            ],
        ),
        "seis.attrib.inst_freq" => doc(
            "Vertical time derivative of unwrapped instantaneous phase (Hz), capturing local dominant carrier frequency.",
            "f_inst(t) = (1 / 2π) · dφ(t)/dt = (x·H'[x] − x'·H[x]) / (2π·(x² + H[x]² + ε))",
            "Low-frequency anomalies below reservoirs often mark gas attenuation shadows; abrupt shifts mark bed-thickness changes and fracture zones.",
            &[
                "Taner, M. T., Koehler, F., & Sheriff, R. E. (1979). Complex seismic trace analysis. Geophysics, 44(6), 1041–1063.",
            ],
        ),
        "seis.attrib.apparent_polarity" => doc(
            "Sign of the raw seismic trace evaluated at envelope peaks, weighted by envelope magnitude.",
            "AP(t) = sign(x(t)) · E(t)",
            "Distinguishes hard positive impedance kicks (carbonates, tight streaks) from soft negative bright spots (Class III gas sands).",
            &[
                "Taner, M. T., Koehler, F., & Sheriff, R. E. (1979). Complex seismic trace analysis. Geophysics, 44(6), 1041–1063.",
            ],
        ),
        "seis.attrib.deriv1" => doc(
            "First vertical time derivative of seismic amplitude, applying a +90° phase shift and high-frequency ramp (+iω).",
            "D1(t) = (x(t + Δt) − x(t − Δt)) / (2·Δt)",
            "Sharpens zero crossings and emphasizes subtle high-frequency stratigraphic detail; boosts noise slightly so pair with conditioned seismic.",
            &["Barnes, A. E. (2016). Handbook of Poststack Seismic Attributes. SEG."],
        ),
        "seis.attrib.deriv2" => doc(
            "Second vertical time derivative of seismic amplitude (−ω² transfer function), measuring local waveform curvature.",
            "D2(t) = (x(t + Δt) − 2·x(t) + x(t − Δt)) / Δt²",
            "Enhances thin-bed doublets and reflector sharpness without changing zero-phase polarity (inverted sign).",
            &["Barnes, A. E. (2016). Handbook of Poststack Seismic Attributes. SEG."],
        ),
        "seis.attrib.bandpass" => doc(
            "Zero-phase cosine-tapered Ormsby/FFT frequency-domain bandpass filter.",
            "X_bp(f) = X(f) · W_cos(f; f_low, f_high)\nx_bp(t) = IFFT[X_bp(f)]",
            "Isolates target frequency bands to remove low-frequency ground-roll/DC drift or high-frequency random noise with zero phase distortion.",
            &["Yilmaz, Ö. (2001). Seismic Data Analysis. SEG Investigations in Geophysics No. 10."],
        ),
        "seis.attrib.gsd" => doc(
            "Generalized Spectral Decomposition (GSD) using Morlet wavelet convolution or normalized correlation at a target tuning frequency.",
            "ψ(t; f₀, N) = exp(−t² / 2σ²) · exp(i·(2πf₀t + φ₀)),  σ = N / (2πf₀)\nGSD(t; f₀) = |x(t) * ψ(t; f₀)|   (tuning thickness Δt_tune ≈ 1 / (2·f₀))",
            "Isolates thin beds tuned to carrier frequency f₀. Lower f₀ illuminates thicker channels; higher f₀ illuminates thinner overbank/crevasse splays.",
            &[
                "Partyka, G., Gridley, J., & Lopez, J. (1999). Interpretational applications of spectral decomposition in reservoir characterization. The Leading Edge, 18(3), 353–360.",
                "Sinha, S., Routh, P. S., Anno, P. D., & Castagna, J. P. (2005). Spectral decomposition of seismic data with continuous-wavelet transform. Geophysics, 70(6), P19–P25.",
            ],
        ),
        "seis.attrib.gsd_rgb_cubes" => doc(
            "3-band Morlet Spectral Decomposition emitting matched Red (low), Green (mid), and Blue (high) frequency cubes for RGB geomorphology blending.",
            "R(t) = |x * ψ(f_R)|,  G(t) = |x * ψ(f_G)|,  B(t) = |x * ψ(f_B)|\nChoose f_R < f_G < f_B inside the −15 dB usable bandwidth.",
            "Co-blending R/G/B on horizon or stratal slices creates vivid maps of meandering channels, point bars, incised valleys, and fan lobes.",
            &[
                "Henderson, J., Purves, S. J., Fisher, G., & Leppard, C. (2008). Delineation of geological elements from RGB color blending of seismic attribute volumes. The Leading Edge, 27(3), 342–350.",
            ],
        ),
        "seis.attrib.low_freq_shadow" => doc(
            "Direct Hydrocarbon Indicator measuring the ratio of low-frequency to high-frequency spectral energy beneath potential gas reservoirs.",
            "LFS(t) = |GSD(t; f_low)| / (|GSD(t; f_high)| + ε)",
            "High-Q attenuation in partially gas-saturated sands preferentially absorbs high frequencies, leaving a bright low-frequency energy shadow directly below the pay zone.",
            &[
                "Castagna, J. P., Sun, S., & Siegfried, R. W. (2003). Instantaneous spectral analysis: Detection of low-frequency shadows associated with hydrocarbons. The Leading Edge, 22(2), 120–127.",
            ],
        ),
        "seis.attrib.isa_dominant_freq" => doc(
            "Instantaneous Spectral Analysis via Matching Pursuit decomposition into sparse Morlet wavelet atoms, yielding high-resolution dominant frequency & peak amplitude.",
            "x(t) ≈ Σ_{m=1}^{M} a_m · g_{f_m, τ_m, φ_m}(t)\nf_dom(t) = Σ a_m²·|g_m(t)|²·f_m / Σ a_m²·|g_m(t)|²",
            "Avoids window-length vs. frequency-resolution trade-offs of STFT/CWT, producing ultra-crisp spectral anomalies across thin hydrocarbon reservoirs.",
            &[
                "Castagna, J. P., Sun, S., & Siegfried, R. W. (2003). Instantaneous spectral analysis. The Leading Edge, 22(2), 120–127.",
                "Wang, Y. (2007). Seismic time-frequency spectral decomposition by matching pursuit. Geophysics, 72(1), V13–V20.",
            ],
        ),

        // =========================================================================
        // CONDITIONING & RESOLUTION ENHANCEMENT
        // =========================================================================
        "seis.attrib.agc" => doc(
            "Automatic Gain Control (AGC): sliding-window RMS trace equalization compensating for geometric spreading and attenuation with depth.",
            "g(t) = target_rms / (√( (1/(2W+1)) Σ_{k=-W}^{W} x(t+k)² ) + floor)\nx_agc(t) = x(t) · g(t)",
            "Great for visualizing deep weak reflectors and structural continuity; do NOT use AGC-scaled volumes for quantitative bright-spot or AVO amplitude analysis.",
            &["Yilmaz, Ö. (2001). Seismic Data Analysis, Vol. 1. SEG."],
        ),
        "seis.attrib.spectral_whitening" => doc(
            "Frequency-domain spectral whitening / blueing that balances weak high frequencies within the usable band to sharpen vertical resolution.",
            "X_w(f) = X(f) · (|f|^β / (S_smooth(|X(f)|) + ε)) · W_band(f)\nβ = 0 → flat whitening;  β ∈ (0, 0.5] → spectral blueing (matching well reflectivity).",
            "Broadens the seismic wavelet, separates closely spaced thin beds, and sharpens fault terminations. Keep f_high within the −15 dB signal band to avoid boosting high-frequency noise.",
            &[
                "Lancaster, S., & Whitcombe, D. (2000). Fast-track 'coloured' inversion. 70th SEG Annual Meeting Expanded Abstracts, 1572–1575.",
                "Blache-Fraser, G., & Neep, J. (2004). Increasing seismic resolution using spectral blueing and colored inversion. SEG Expanded Abstracts.",
            ],
        ),
        "seis.attrib.sof_kuwahara" => doc(
            "Structure-Oriented Kuwahara Edge-Preserving Filter (Fehmers & Höcker): removes random noise strictly along reflector dip while sharpening fault breaks.",
            "For 9 overlapping dip-steered sectors S_k around (il, xl, z):\nk* = argmin_k Var(S_k)\nx_sof(il, xl, z) = Mean(S_{k*})   (blended smoothly if edge strength is low)",
            "Unlike isotropic smoothing (which blurs faults), choosing the minimum-variance dip-aligned sector preserves sharp discontinuities. Run BEFORE coherence, curvature, or MPE auto-tracking.",
            &[
                "Fehmers, G. C., & Höcker, C. F. W. (2003). Fast structural interpretation with structure-oriented filtering. Geophysics, 68(4), 1286–1293.",
                "Luo, Y., Marhoon, M., Al Dossary, S., & Alfaraj, M. (2002). Edge-preserving smoothing and applications. The Leading Edge, 21(2), 136–158.",
            ],
        ),
        "seis.attrib.colored_inversion" => doc(
            "Seismic Colored Inversion (SCI): designs a single −90° spectral-shaping operator matching well acoustic impedance spectra (f^α) to produce calibrated relative AI.",
            "Z_well(f) ∝ f^{α}  (typically α ≈ −0.7 to −1.1)\nO(f) = −i · (|f|^{α} / (S_seis(f) + ε)) · W_band(f)\nAI_rel(t) = IFFT[ X(f) · O(f) ]",
            "Faster and more stable than sparse-spike inversion, with zero starting-model bias. Automatically calibrates α from loaded wells (sonic/density) or uses default α = −0.85 when no wells exist.",
            &[
                "Lancaster, S., & Whitcombe, D. (2000). Fast-track 'coloured' inversion. SEG Technical Program Expanded Abstracts, 1572–1575.",
            ],
        ),

        // =========================================================================
        // GEOMETRY, DISCONTINUITY, CURVATURE & FAULT ENHANCEMENT
        // =========================================================================
        "seis.attrib.similarity" => doc(
            "Multi-trace waveform similarity (C1/C2 semblance coherence) measuring lateral continuity in [0, 1].",
            "S(il, xl, z) = Σ_w (Σ_m x_m(z+w))² / (M · Σ_w Σ_m x_m(z+w)² + ε) ∈ [0, 1]",
            "Low values (dark) highlight faults, fractures, channel edges, and karst collapses; high values (bright) indicate continuous undisturbed bedding.",
            &[
                "Bahorich, M., & Farmer, S. (1995). 3-D seismic discontinuity for faults and stratigraphic features: The coherence cube. The Leading Edge, 14(10), 1053–1058.",
                "Marfurt, K. J., Kirlin, R. L., Farmer, S. L., & Bahorich, M. S. (1998). 3-D seismic attributes using a semblance-based coherency algorithm. Geophysics, 63(4), 1150–1165.",
            ],
        ),
        "seis.attrib.eigen_coherence_c3" => doc(
            "Eigenstructure Coherence (C3 / Energy Ratio Similarity): computes dominant eigenvalue energy ratio of the dip-steered multi-trace covariance matrix.",
            "C_ij = Σ_{w=-W}^{W} x_i(z + p·Δil + q·Δxl + w) · x_j(...)\nC3 = λ_max(C) / (Trace(C) + ε) ∈ [1/M, 1]",
            "Dramatically sharper and less sensitive to random noise and amplitude variations than C1/C2 similarity, cleanly separating faults and subtle stratigraphic edges.",
            &[
                "Gersztenkorn, A., & Marfurt, K. J. (1999). Eigenstructure-based coherence computations as an aid to 3-D structural and stratigraphic mapping. Geophysics, 64(5), 1468–1479.",
            ],
        ),
        "seis.attrib.dip_guided_variance" => doc(
            "1 − semblance computed strictly along local 3D structural dip to eliminate stair-stepping artifacts on dipping strata.",
            "p = ∂z/∂il,  q = ∂z/∂xl  (from local 3D structure tensor)\nVar_dip = 1 − Semblance_along_(p, q) ∈ [0, 1]",
            "High values mark true structural discontinuities and channel edges without false low-coherence banding on steep anticline flanks.",
            &[
                "Marfurt, K. J., Sudhaker, V., Gersztenkorn, A., Crawford, K. D., & Nissen, S. E. (1999). Coherency calculations in the presence of structural dip. Geophysics, 64(1), 104–111.",
            ],
        ),
        "seis.attrib.sobel" => doc(
            "Normalized 3D seismic Sobel edge magnitude measuring lateral amplitude gradient across inline and crossline directions.",
            "G_il = ∂x/∂il (Sobel),  G_xl = ∂x/∂xl (Sobel)\nSobel3D = √(G_il² + G_xl²) / (RMS_local + ε)",
            "Sharpens crisp amplitude edges along channel margins, salt flanks, and fault cuts—especially effective when combined with Coherence.",
            &[
                "Aqrawi, A. A., & Boe, T. H. (2011). Improved fault segmentation using a dip guided and modified 3D Sobel filter. SEG Technical Program Expanded Abstracts, 999–1003.",
            ],
        ),
        "seis.attrib.chaos" => doc(
            "Gradient Structure Tensor eigenvalue dispersion in [0, 1] measuring lack of local reflector organization.",
            "T = G_σ * (∇x ∇xᵀ)   with eigenvalues λ₁ ≥ λ₂ ≥ λ₃ ≥ 0\nChaos = 2·λ₂ / (λ₁ + λ₃ + ε) − 1   (or 1 − (λ₁ − λ₂)/(λ₁ + λ₂ + ε))",
            "High Chaos cleanly isolates salt diapirs, gas chimneys, karst collapse breccia, and chaotic mass-transport complexes (MTCs).",
            &[
                "Randen, T., Pedersen, S. I., & Sønneland, L. (2001). Automatic extraction of fault surfaces from three-dimensional seismic data. SEG Expanded Abstracts, 551–554.",
            ],
        ),
        "seis.attrib.gst_dip_set" => doc(
            "Full 3D Gradient Structure Tensor decomposing reflector orientation into Inline Dip, Crossline Dip, Dip Magnitude, Coherence, and Chaos in one pass.",
            "T = G_{σ_xy, σ_z} * (∇x ∇xᵀ),  principal eigenvector v₁ = (g_il, g_xl, g_z)\np = −g_il / g_z,  q = −g_xl / g_z,  |dip| = √(p² + q²)\nCoherence = (λ₁ − λ₂) / (λ₁ + λ₂ + ε)",
            "Foundational structural suite: feeds dip-guided horizon tracking, dip-steered filtering, curvature, fault extraction, and salt detection.",
            &[
                "Bakker, P. (2002). Image Structure Analysis for Seismic Interpretation. PhD Thesis, Delft University of Technology.",
                "van Vliet, L. J., & Verbeek, P. W. (1995). Estimators for orientation and anisotropy in digitized images. ASCI.",
            ],
        ),
        "seis.attrib.curv_pos" => doc(
            "Most-Positive 3D structural curvature (k_pos) measuring upward-convex reflector bending from spatial derivatives of structural dip.",
            "a = ½·∂p/∂il,  b = ½·∂q/∂xl,  c = ½·(∂p/∂xl + ∂q/∂il)\nk_pos = (a + b) + √((a − b)² + c²)",
            "Highlights anticlines, dome crests, footwall upthrown fault blocks, carbonate buildups, and differential-compaction highs over sand channels.",
            &[
                "Roberts, A. (2001). Curvature attributes and their application to 3D interpreted horizons. First Break, 19(2), 85–100.",
                "Al-Dossary, S., & Marfurt, K. J. (2006). 3D volumetric multispectral estimates of reflector curvature and rotation. Geophysics, 71(5), P41–P51.",
            ],
        ),
        "seis.attrib.curv_neg" => doc(
            "Most-Negative 3D structural curvature (k_neg) measuring downward-concave reflector bending from spatial derivatives of structural dip.",
            "a = ½·∂p/∂il,  b = ½·∂q/∂xl,  c = ½·(∂p/∂xl + ∂q/∂il)\nk_neg = (a + b) − √((a − b)² + c²)",
            "Highlights synclines, hanging-wall downthrown fault sides, incised valley / channel axes, and collapse bowls.",
            &[
                "Roberts, A. (2001). Curvature attributes and their application to 3D interpreted horizons. First Break, 19(2), 85–100.",
                "Al-Dossary, S., & Marfurt, K. J. (2006). Geophysics, 71(5), P41–P51.",
            ],
        ),
        "seis.attrib.shape_curvature" => doc(
            "Roberts (2001) & Koenderink morphometric suite emitting 3D Dip Azimuth, Curvedness (intensity), and Shape Index (structural geometry archetype).",
            "Azimuth = atan2(q, p) ∈ [−180°, 180°]\nCurvedness  c = √((k_pos² + k_neg²) / 2) ≥ 0\nShape Index s = (2/π)·atan2(k_pos + k_neg, k_pos − k_neg) ∈ [−1, +1]\n  (−1=Bowl, −0.5=Valley, 0=Saddle, +0.5=Ridge, +1=Dome)",
            "Separates HOW MUCH a bed is bent (Curvedness — correlates with open fractures) from WHAT SHAPE it has (Shape Index — distinguishes domes from ridges and channels).",
            &[
                "Roberts, A. (2001). Curvature attributes and their application to 3D interpreted horizons. First Break, 19(2), 85–100.",
                "Koenderink, J. J., & van Doorn, A. J. (1992). Surface shape and curvature scales. Image and Vision Computing, 10(8), 557–564.",
            ],
        ),
        "seis.attrib.aberrancy" => doc(
            "3D Volumetric Aberrancy (Flexure): third-order spatial derivative measuring how rapidly reflector curvature changes laterally.",
            "p = ∂z/∂il,  q = ∂z/∂xl,  k_mean = ½·(∂p/∂il + ∂q/∂xl)\nA_il = ∂k_mean/∂il,  A_xl = ∂k_mean/∂xl\n|A| = √(A_il² + A_xl²),  Az_A = atan2(A_xl, A_il)",
            "Peaks directly at the inflection point of monoclines and sub-seismic faults where throw is too small for Coherence to fire, mapping subtle fracture corridors.",
            &[
                "Qi, X., & Marfurt, K. J. (2018). Volumetric aberrancy to map subtle faults and flexures. Interpretation, 6(2), T349–T365.",
                "Di, H., & Gao, D. (2016). Volumetric seismic flexure for fracture detection. Geophysics, 81(4).",
            ],
        ),
        "seis.attrib.reflector_convergence" => doc(
            "Measures lateral convergence/divergence of local reflector dip vectors to highlight stratigraphic thinning, pinch-outs, and unconformity wedges.",
            "n(il, xl, z) = (−p, −q, 1) / √(p² + q² + 1)\nConv = ‖∂n/∂z‖ = √((∂p/∂z)² + (∂q/∂z)²)",
            "High values mark angular unconformities, stratigraphic onlaps/offlaps, channel-levee wedges, and syndepositional growth-fault thickening.",
            &[
                "Marfurt, K. J., & Rich, J. (2010). Beyond curvature — Volumetric estimates of reflector rotation and convergence. SEG Expanded Abstracts, 1467–1472.",
            ],
        ),
        "seis.attrib.dip_steered_median" => doc(
            "Edge-preserving 3D dip-steered median filter suppressing spiky random noise along local reflector planes.",
            "x_med(il, xl, z) = median_{Δil, Δxl ∈ [-r, r]} x(il + Δil, xl + Δxl, z + p·Δil + q·Δxl)",
            "Cleans impulsive noise while retaining sharp step discontinuities across faults; ideal lightweight pre-conditioner before attribute calculation.",
            &[
                "dGB Earth Sciences / OpendTect Dip-Steering & Median Filter Documentation.",
                "Fehmers, G. C., & Höcker, C. F. W. (2003). Geophysics, 68(4), 1286–1293.",
            ],
        ),
        "seis.attrib.glcm_texture" => doc(
            "Gray-Level Co-Occurrence Matrix (GLCM) texture suite quantifying seismic facies fabric via Energy, Homogeneity, Contrast, and Entropy.",
            "P(i, j) = normalized co-occurrence counts at quantized levels L\nEnergy = Σ P²;  Homogeneity = Σ P/(1+|i−j|)\nContrast = Σ P·(i−j)²;  Entropy = −Σ P·ln(P)",
            "Quantifies reflector roughness vs. smoothness to separate chaotic reefs, salt bodies, and slumped MTCs from parallel hemipelagic shales.",
            &[
                "Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. IEEE Trans. SMC, 3(6), 610–621.",
                "Gao, D. (2003). Volume texture extraction for 3D seismic visualization and interpretation. Geophysics, 68(4), 1294–1302.",
            ],
        ),
        "seis.attrib.fault_likelihood" => doc(
            "Hale (2013) Thinned Fault Likelihood: scans candidate fault strikes & dips via fault-oriented semblance and thins ridges to 1-voxel probability + strike + dip.",
            "s(φ, θ) = fault-oriented semblance smoothed along plane (strike φ, dip θ)\nFL = max_{φ, θ} (1 − s(φ, θ))^p ∈ [0, 1]\nTFL = non-maximum suppression normal to optimal fault plane (φ*, θ*)",
            "Produces razor-sharp, continuous 3D fault ridges plus exact fault strike & dip angles — gold-standard non-ML input for Ant Tracking and fault surface extraction.",
            &[
                "Hale, D. (2013). Methods to compute fault images, extract fault surfaces, and estimate fault throws from 3D seismic images. Geophysics, 78(2), O33–O43.",
            ],
        ),
        "seis.attrib.fault_enhance" => doc(
            "Directional Fault Enhancement Filter (FEF): boosts planar fault-aligned continuity while suppressing horizontal stratigraphic noise and acquisition footprints.",
            "Compute eigen-orientation of local discontinuity tensor (fault normal n_f)\nFEF(x) = directional planar smoothing orthogonal to n_f × sharpness suppression along n_f",
            "Bridges small gaps in Coherence / Fault Likelihood volumes so subtle fault planes stand out cleanly before Ant Tracking or manual stick picking.",
            &[
                "Hale, D. (2013). Geophysics, 78(2), O33–O43.",
                "Lavialle, O., Pop, S., Germain, C., Donias, M., Guillon, S., Keskes, N., & Berthoumieu, Y. (2007). Seismic fault preserving diffusion. Journal of Applied Geophysics, 61(2), 132–141.",
            ],
        ),
        "seis.attrib.sof_diffusion" => doc(
            "Hale (2009) Structure-Oriented Fault-Preserving Diffusion solving a symmetric positive-definite anisotropic diffusion PDE strictly along dipping reflector planes while halting diffusion across fault discontinuities.",
            "(I + α · ∇ᵀ D ∇) u = f,   α = ½ σ²\nD = w · (I − u₁ u₁ᵀ),   w = e_p^p · (1 − FL)²\nwhere u₁ is the unit reflector normal and e_p is local planarity.",
            "Removes random seismic noise smoothly along dipping strata while preserving razor-sharp fault breaks and faithful thin-bed amplitudes—avoiding Kuwahara blocky artifacts.",
            &[
                "Hale, D. (2009). Structure-oriented smoothing and semblance. CWP Report 635, Colorado School of Mines.",
                "Fehmers, G. C., & Höcker, C. F. W. (2003). Fast structural interpretation with structure-oriented filtering. Geophysics, 68(4), 1286–1293.",
            ],
        ),
        "seis.attrib.unconformity_likelihood" => doc(
            "Wu & Hale (2015) Asymmetric Structure-Tensor Unconformity Likelihood computing strictly one-sided upward (causal) and downward (anti-causal) structure tensors to detect polarity-independent angular unconformities.",
            "T⁻(z) = CausalSmooth(∇x ∇xᵀ; z' < z),   T⁺(z) = AntiCausalSmooth(∇x ∇xᵀ; z' > z)\nθ = arccos(|n⁻_phys · n⁺_phys|)\nUL = clamp(sin θ / sin θ_sat, 0, 1)^p · √(e_p⁻ · e_p⁺)",
            "Peaks sharply at erosional truncations and onlap surfaces even where seismic reflection polarity flips laterally across truncated sub-crop beds, while staying near zero inside conformable intervals and chaotic salt cores.",
            &[
                "Wu, X., & Hale, D. (2015). 3D seismic image processing for unconformities. Geophysics, 80(4), IM41–IM51.",
            ],
        ),
        "seis.attrib.fault_osv" => doc(
            "Wu & Fomel (2018) Optimal Surface Voting (OSV): extracts orientation-modulated local optimal fault patches via 2D dynamic programming around high-likelihood seeds and votes onto a continuous 3D fault surface probability cube.",
            "For each seed (p₀, φ₀, θ₀): L(s, d, n) = FL(p₀ + s u_s + d u_d + n u_n) · cos²(Δφ) · cos²(Δθ)\nn*(s, d) = argmax_{|Δn|≤1} Σ L(s, d, n(s, d))   →   Vote(p(s, d, n*)) += q_surf · w_taper",
            "Bridges gaps and noise dropouts along true fault surfaces while suppressing isolated noise and keeping intersecting opposite-dipping conjugate X-faults cleanly separated.",
            &[
                "Wu, X., & Fomel, S. (2018). Automatic fault interpretation with optimal surface voting. Geophysics, 83(5), O67–O77.",
                "Hale, D. (2013). Methods to compute fault images, extract fault surfaces, and estimate fault throws from 3D seismic images. Geophysics, 78(2), O33–O43.",
            ],
        ),
        "seis.attrib.footprint_suppress" => doc(
            "Adaptive 2D kx–ky spectral acquisition footprint notch filter suppressing periodic inline/crossline striping on time and flattened stratal slices while leaving oblique geology and channels intact.",
            "F(k_il, k_xl) = FFT2D[x(il, xl, z)]\nFor on-axis high-wavenumber spikes (k_il = 0 or k_xl = 0, |k| ≥ k_min) exceeding R · P_bg:\nF ← F · (1 − s · (P − R·P_bg) / P)",
            "Eliminates linear survey-grid striping that otherwise mimics straight channels or vertical faults on flattened stratal slices.",
            &[
                "Marfurt, K. J., Scheet, R. M., Sharp, J. A., & Harper, M. G. (1998). Suppression of the acquisition footprint for seismic sequence attribute mapping. Geophysics, 63(3), 1024–1035.",
            ],
        ),
        "seis.attrib.frangi_vesselness" => doc(
            "2D Multi-Scale Frangi Hessian Vesselness evaluated per stratal Z-slice to illuminate meandering fluvial/submarine channels, oxbows, and tributaries while suppressing flat sheet reflectors and circular blobs.",
            "H_σ = σ² · ∇²_xy (G_σ * I)   with eigenvalues |λ₁| ≤ |λ₂|\nR_B = |λ₁| / |λ₂|,   S = √(λ₁² + λ₂²)\nV_σ = exp(−R_B² / 2β²) · (1 − exp(−S² / 2c²))   (for bright ridge λ₂ < 0);   V = max_σ V_σ",
            "Run on flattened Sweetness, RMS Energy, or GSD Spectral slices before closed bank-to-bank channel polygon extraction so sheet sands and circular bright spots are rejected cleanly.",
            &[
                "Frangi, A. F., Niessen, W. J., Vincken, K. L., & Viergever, M. A. (1998). Multiscale vessel enhancement filtering. MICCAI 1998, LNCS 1496, 130–137.",
                "Posamentier, H. W. (2004). Seismic geomorphology: Imaging elements of depositional systems from shelf to deep basin using 3D seismic data. Geological Society of London Memoirs, 29, 11–24.",
            ],
        ),
        "seis.attrib.gas_chimney" => doc(
            "3D Gas Chimney / Fluid-Escape Pipe Likelihood combining dip-invariant 3D gradient structure-tensor chaos, dip-tolerant waveform decorrelation, lateral ring amplitude dimming, and vertical column contrast relative to horizontal background.",
            "D(x) = 0.55 · C_GST(x) + 0.45 · (1 − S_4nb(x))\nV_col(x) = avg_{|Δz| ≤ z_half} [ D(x) · (0.65 + 0.45 · clamp(1 − RMS(x)/RMS_ring(x), 0, 1)) ]\nL_chimney(x) = clamp(1.65 · max(0, V_col(x) − 0.85 · avg_{ring} V_col), 0, 1)",
            "Isolates sub-vertical fluid-escape pipes and gas chimneys (e.g. above salt domes or deep faults) while suppressing flat chaotic beds and dead mute zones.",
            &[
                "Meldahl, P., Heggland, R., Bril, B., & de Groot, P. (2001). Identifying faults and gas chimneys using multiattributes and neural networks. The Leading Edge, 20(5), 474–482.",
                "Tingdahl, K. M., Bril, A. H., & de Groot, P. F. (2001). Improving seismic chimney detection using directional attributes. Journal of Petroleum Science and Engineering, 29(3–4), 205–211.",
            ],
        ),
        "seis.attrib.local_chaos_texture" => doc(
            "3D Local Chaos & GLCM-Proxy Texture Volume combining rotationally invariant 3D gradient structure-tensor disorder with normalized lateral Laplacian roughness over a bounded ±r_xy × ±r_z window.",
            "C_GST = 1 − √(clamp((3·‖J‖_F² / tr(J)² − 1) / 2, 0, 1))\nR_lap = clamp(√(avg[(∇²_xy x)²] / (avg[x²] + ε)), 0, 1)\nT_chaos = clamp(0.65 · C_GST + 0.35 · R_lap, 0, 1)",
            "Quantifies internal reflector disorder for separating chaotic salt diapirs, tabular mass-transport complex (MTC) slumps, and unsupervised 3D seismic facies from continuous layered strata.",
            &[
                "Randen, T., Pedersen, S. I., & Sønneland, L. (2001). Automatic extraction of fault surfaces from three-dimensional seismic data. SEG Technical Program Expanded Abstracts, 551–554.",
                "Chopra, S., & Marfurt, K. J. (2007). Seismic Attributes for Prospect Identification and Reservoir Characterization. SEG Geophysical Developments Series No. 11.",
            ],
        ),

        // =========================================================================
        // 2D SURFACE KERNELS & HORIZON / FAULT OPERATORS
        // =========================================================================
        "seis.surface.despike" => doc(
            "2D fault-aware median despiker removing cycle-skip outliers on interpreted horizon grids without smearing across fault tears.",
            "For each valid cell (i, j): m = median of same-side-of-fault 3×3 neighbors\nReject/replace z(i,j) if |z(i,j) − m| > threshold_samples.",
            "Cleans single-trace MPE cycle-skips cleanly while preserving sharp fault escarpments.",
            &["OpendTect / Petrel Horizon Filtering & Despiking Workflow."],
        ),
        "seis.surface.fault_smooth" => doc(
            "Fault-masked iterative 2D Laplacian smoothing that removes high-frequency grid jitter strictly inside each fault block.",
            "z^{(k+1)}(i,j) = (1 − λ)·z^{(k)}(i,j) + λ · avg_{n ∈ N_same_block(i,j)} z^{(k)}(n)",
            "Smooths noisy picked horizons for clean contour maps and curvature analysis without bleeding elevation across fault planes.",
            &["Smith, W. H. F., & Wessel, P. (1990). Gridding with continuous curvature splines in tension. Geophysics, 55(3), 293–305."],
        ),
        "seis.surface.horizon_curvature" => doc(
            "Roberts (2001) 2D horizon surface morphometrics: fits a local quadratic surface to an interpreted Horizon3D to compute Dip, Azimuth, Curvature, Curvedness, and Shape Index.",
            "z(x, y) ≈ a·x² + b·y² + c·xy + d·x + e·y + f\nDip = √(d² + e²);  k_pos/neg = (a + b) ± √((a − b)² + c²)\nCurvedness = √((k_pos² + k_neg²)/2);  SI = (2/π)·atan2(k_pos+k_neg, k_pos−k_neg)",
            "Ultra-fast 2D structural diagnostics directly on interpreted horizons; highlights subtle flexures, fracture trends, and 4-way closures without running a 3D volume cube.",
            &["Roberts, A. (2001). Curvature attributes and their application to 3D interpreted horizons. First Break, 19(2), 85–100."],
        ),
        "seis.interp.grid_horizon" => doc(
            "OpendTect/Petrel-grade fault-aware 2D horizon interpolation supporting Dip-Guided Seismic-Trend Residual Minimum Curvature (Background SteeringCube + continuous-reflector wavefront locking), Tensioned Minimum Curvature (∇⁴z=0), Delaunay TIN, and Fault-Aware IDW.",
            "1) Dip Trend (SteeringCube): ∇·(w(∇Z_trend − p_bg(x, Z))) = 0  (fault-blocked, median-filtered dip)\n2) Residual Gridding: r_k = Z_pick − Z_trend;  (1 − T)·∇⁴r − T·∇²r = 0;  Z = Z_trend + r\n3) Continuous-Reflector Lock: wavefront parabolic sub-sample snap gated by Pearson r ≥ r_min & seed-wavelet match",
            "Use 'Dip-Guided Trend' with 'Lock to Continuous Reflector' so interpolated grids follow buried anticlines/flanks along the 3D seismic trend rather than cutting across reflectors. Use 'Only Holes' with max_hole_size to keep salt diapirs and wide fault heaves open.",
            &[
                "de Groot, P., Huck, A., de Bruin, G., Hemstra, N., & Bedford, J. (2010). The HorizonCube: A step change in seismic interpretation. First Break, 28(9), 67–72.",
                "Smith, W. H. F., & Wessel, P. (1990). Gridding with continuous curvature splines in tension. Geophysics, 55(3), 293–305.",
                "Briggs, I. C. (1974). Machine contouring using minimum curvature. Geophysics, 39(1), 39–48.",
            ],
        ),
        "seis.interp.make_surface" => doc(
            "One-click Petrel-style 'Make Surface' despiking cycle-skips and sealing interior holes via fault-aware Tensioned Biharmonic Minimum Curvature.",
            "1) Despike cycle-skips (3×3 fault-masked median)\n2) Solve (1 − T)·∇⁴z − T·∇²z = 0 over bounded holes (radius ≤ max_radius)",
            "Fast cleanup after 3D seed auto-tracking to produce watertight, contour-ready structural surfaces.",
            &["Smith, W. H. F., & Wessel, P. (1990). Geophysics, 55(3), 293–305."],
        ),
        "seis.interp.track_horizon" => doc(
            "Fault-constrained 3D waveform-correlation auto-tracker (MPE) propagating from a snapped seed pick while stopping against 3D fault planes.",
            "r(u, v) = Σ (u − ū)(v − v̄) / (‖u − ū‖·‖v − v̄‖) ≥ r_min\nPriority-queue wavefront expansion ordered by highest correlation; edges crossing any FaultSurface are blocked.",
            "Drop seeds on both sides of major faults to track separate fault blocks cleanly without cycle-skipping across throw gaps.",
            &["Dorn, G. A. (1998). Modern 3-D seismic interpretation. The Leading Edge, 17(9), 1262–1272."],
        ),
        "seis.interp.mhe_horizon" | "mojo.interp.mhe_horizon_3d" => doc(
            "Least-squares 3D horizon extraction combining local structure-tensor reflection slopes with multi-grid Dynamic Time Warping (DTW) trace correlations in Pure Mojo ABI v3.",
            "Minimize Σ w²(‖∇_xy z − p(x, z)‖² ) + Σ_{(p,m)} s_{pm}·w_{pm}²·((z_m − z_p) − u_{pm}^{DTW})²\nSolved via outer fixed-point updates + Preconditioned CG with symmetric local-smoothing preconditioner M = C·S_il·S_xl(2σ)·S_il·C pinning all control points.",
            "Tracks phase-consistent reflectors automatically across major faults and discontinuities from as few as a single seed point: coarse-grid DTW correlations bridge throws where local slopes break down.",
            &[
                "Wu, X., & Fomel, S. (2018). Least-squares horizons with local slopes and multigrid correlations. Geophysics, 83(4), IM29–IM40.",
                "Hale, D. (2013). Dynamic warping of seismic images. Geophysics, 78(2), S105–S115.",
            ],
        ),
        "seis.interp.mhe_horizon_stack" => doc(
            "One-click unconformity-bounded multi-horizon Wu & Fomel (2018) MHE stack: computes 3D local slopes once, partitions the volume by angular unconformities, auto-seeds vertically spaced prominent reflectors, extracts all fault-jumping 3D surfaces in Pure Mojo, and emits fault-horizon cutoffs & heave polygons.",
            "For each unconformity-bounded package [z_top, z_bot] and spaced seed k:\nz_k* = argmin_z Σ w²‖∇_xy z − p‖² + Σ_{(p,m)} s_{pm} w_{pm}² ((z_m − z_p) − u_{pm}^{DTW})²\nClipped strictly to unconformities with monotonic stratigraphic age ordering.",
            "Builds a complete basin-wide horizon framework across fault blocks in a single run without losing events at faults or leaking conformable horizons across erosional unconformities.",
            &[
                "Wu, X., & Fomel, S. (2018). Least-squares horizons with local slopes and multigrid correlations. Geophysics, 83(4), IM29–IM40.",
                "Wu, X., & Hale, D. (2015). 3D seismic image processing for unconformities. Geophysics, 80(4), IM41–IM51.",
            ],
        ),
        "seis.interp.unfault_volume" => doc(
            "Wu & Hale (2016) 3D Fault Throw Estimation & Least-Squares Unfaulting: estimates dip-compensated cross-fault throws via strain-bounded 1D DTW along every 3D fault mesh, solves a fault-decoupled SPD shift volume with zero smoothing across fault planes, and resamples a healed unfaulted seismic cube + bijective inverse map.",
            "Minimize Σ_{(p,q)∉F} w_sm(u_p − u_q)² + Σ_{(a,b)∈Slips} w_slip((u_a − u_b) + t_z(a,b))² + ε Σ u_p²\nU(il, xl, z) = MonotonicProject(z + u(il, xl, z));   S_unfaulted(z_u) = Sinc8[S_orig(U⁻¹(z_u))]",
            "Heals reflector offsets across every fault while preserving regional structural dip, making downstream horizon picking and global RGT flattening dramatically cleaner—and allowing exact re-faulting back to original structural space.",
            &[
                "Wu, X., & Hale, D. (2016). 3D seismic image processing for faults. Geophysics, 81(2), IM1–IM11.",
                "Hale, D. (2013). Dynamic warping of seismic images. Geophysics, 78(2), S105–S115.",
            ],
        ),
        "seis.interp.fault_cutoffs" => doc(
            "Intersects continuous 3D fault surface meshes with an interpreted horizon to measure vertical throw, lateral heave, kinematic style, and closed heave polygons.",
            "Throw = z_hanging − z_footwall;  Heave = horizontal gap across fault plane\nNormal fault if extension gap / hanging-wall down; Reverse if overlap / hanging-wall up.",
            "Generates closed fault-heave polygons automatically for sealing fault-block maps, volumetrics, and trap analysis.",
            &["Yielding, G., Freeman, B., & Needham, D. T. (1997). Quantitative fault seal prediction. AAPG Bulletin, 81(6), 897–917."],
        ),
        "seis.surface.horizon_attribute" => doc(
            "Extracts seismic or attribute statistics (amplitude, RMS window, max-abs, peaks/troughs, reflection intensity) sampled along a 3D horizon surface.",
            "A_hor(il, xl) = Op_{k ∈ [-W, +W]} V(il, xl, z_hor(il, xl) + k)",
            "Essential for mapping amplitude anomalies, channel belts, and DHI conformance to structural contours.",
            &["Brown, A. R. (2011). Interpretation of Three-Dimensional Seismic Data (7th ed.). SEG/AAPG."],
        ),
        "seis.surface.isopach" => doc(
            "Computes vertical thickness (isochore / isopach) between two interpreted horizons in survey physical units (ms or m) and flags stratigraphic crossings.",
            "ΔZ(il, xl) = (z_lower(il, xl) − z_upper(il, xl)) · Δz_step",
            "Thinning highlights paleohighs, differential compaction, and erosion; thickening maps depocenters, growth-fault hanging walls, and incised valleys.",
            &["Brown, A. R. (2011). Interpretation of Three-Dimensional Seismic Data. SEG/AAPG."],
        ),

        // =========================================================================
        // FLATTENING & RGT
        // =========================================================================
        "seis.rgt.build_horizon_rgt" => doc(
            "Streams a reference-horizon flattened seismic cube and vertically monotonic Relative Geologic Time (RGT) cube out-of-core to .sbrk.",
            "z_flat(il, xl, τ) = x(il, xl, τ + z_ref(il, xl) − z̄_ref)\nRGT(il, xl, z) strictly increasing with z and constant along z_ref(il, xl).",
            "Removes structural tilt/folding around a key horizon to expose paleodepositional geomorphology and Wheeler chronostratigraphic diagrams.",
            &["Stark, T. J. (2004). Relative geologic time (age) volumes — Relating every seismic sample to a geologically reasonable horizon. The Leading Edge, 23(9), 928–932."],
        ),
        "seis.rgt.multi_horizon_rgt" => doc(
            "Multi-Horizon Global RGT & HorizonCube Solver: integrates 3D structural dip simultaneously constrained by ALL visible horizons and fault tears into a monotonic basin-wide RGT + Flattened cube.",
            "Minimize Σ ‖∇_xy τ − (p, q)·(∂τ/∂z)‖² + μ·Σ_{h ∈ Horizons} (τ(z_h) − τ_h)²\nsubject to ∂τ/∂z > 0  (enforced via vertical monotonic projection)",
            "Handles variable stratigraphic thickness and multiple unconformities simultaneously—far more accurate than single-horizon bulk shifting for basin-wide stratal slicing.",
            &[
                "Wu, X., & Hale, D. (2015). Horizon volumes with interpreted constraints. Geophysics, 80(2), IM21–IM33.",
                "Stark, T. J. (2004). The Leading Edge, 23(9), 928–932.",
            ],
        ),
        "seis.rgt.unflatten_volume" => doc(
            "Inverse RGT vertical warp restoring a flattened-domain volume (seismic, fault likelihood, coherence, etc.) to original structural Z geometry using the paired vertical shift / RGT field.",
            "A_orig(il, xl, z) = A_flat(il, xl, u(il, xl, z))\nwhere u = RGT(il, xl, z) in sample-index units, or u = (RGT − z.start) / z.step for physical-Z RGT.\nFor single-horizon flattening: u = z − (z_ref(il, xl) − z̄_ref), so z_orig = z_flat + shift.",
            "Maps attributes computed in Wheeler/flattened space (e.g. Hale fault likelihood) back onto the true structural framework so faults, cutoffs, and throws can be compared with the original seismic volume and horizon/fault interpretation.",
            &[
                "Stark, T. J. (2004). Relative geologic time (age) volumes — Relating every seismic sample to a geologically reasonable horizon. The Leading Edge, 23(9), 928–932.",
                "Wu, X., & Hale, D. (2015). Horizon volumes with interpreted constraints. Geophysics, 80(2), IM21–IM33.",
            ],
        ),
        "seis.rgt.transform_objects" => doc(
            "Bidirectional RGT coordinate warp mapping interpretation objects (Horizons, Faults, watertight 3D Geobodies, Polygons, PointSets, and Structures) cleanly between Flattened (Wheeler / Stratal) space and Original structural space.",
            "Original → Flattened:  τ_flat(il, xl) = RGT(il, xl, z_orig)\nFlattened → Original:  z_orig = RGT⁻¹(il, xl, τ_flat)  via monotonic binary search + sub-sample linear interpolation\n3D Geobodies use pull-mask vertical mapping so stretched strata never tear or form gaps.",
            "Interpret channels, turbidite fans, horizons, or fault polygons cleanly on flat paleogeographic stratal slices, then restore every object accurately into original structural TWT/Depth space.",
            &[
                "Stark, T. J. (2004). Relative geologic time (age) volumes. The Leading Edge, 23(9), 928–932.",
                "Wu, X., & Hale, D. (2015). Horizon volumes with interpreted constraints. Geophysics, 80(2), IM21–IM33.",
            ],
        ),

        // =========================================================================
        // DETECTION, ANT TRACKING & ML QUANTITATIVE INTERPRETATION
        // =========================================================================
        "seis.detect.ant_tracking" => doc(
            "Swarm-intelligence Ant Tracking: releases virtual pheromone-depositing agents into Coherence / Fault Likelihood volumes to connect planar 3D fault networks and extract FaultSurfaces.",
            "Each ant steps along highest discontinuity within cone angle ±θ_max along local fault plane\nPheromone update: P(x) ← (1 − ρ)·P(x) + ΔP_path   if path length ≥ L_min",
            "Run on Eigenstructure Coherence (C3), Fault Likelihood (Hale), or Fault-Enhanced volumes to suppress random noise and trace clean continuous fault planes.",
            &[
                "Pedersen, S. I., Randen, T., Sønneland, L., & Steen, Ø. (2002). Automatic fault extraction using artificial ants. SEG Expanded Abstracts, 512–515.",
            ],
        ),
        "seis.detect.extract_faults" => doc(
            "Extracts dominant dipping planar low-coherence corridors directly into editable 3D FaultSurface stick collections.",
            "Threshold low-coherence volume → 3D connected components → PCA plane fit → strike-ordered vertical fault sticks.",
            "Provides a rapid first-pass structural framework that interpreters can immediately edit, refine, and use as gridding barriers.",
            &["Hale, D. (2013). Geophysics, 78(2), O33–O43."],
        ),
        "seis.detect.salt_diapirs" => doc(
            "Detects chaotic, low-coherence, steep-flank salt diapiric bodies as 3D Geobodies and cataloged GeologicalStructures.",
            "Salt score = low local energy coherence + high internal chaos + bounding steep dip flank.",
            "Useful for rapid salt-body screening and creating exclusion boundaries prior to horizon gridding.",
            &["Aqrawi, A. A., Boe, T. H., & Barros, S. (2011). Detecting salt domes using a dip guided 3D Sobel seismic attribute. SEG Expanded Abstracts."],
        ),
        "seis.detect.gas_dhi" => doc(
            "Scans for Direct Hydrocarbon Indicator bright spots with polarity, vertical amplitude contrast, and low-frequency attenuation evidence.",
            "DHI mask: |x(il,xl,z)| ≥ μ + k·σ_local  + polarity & low-frequency shadow verification.",
            "Always verify extracted bright-spot geobodies for conformance to structural closure contours and flat spots.",
            &["Brown, A. R. (2011). Interpretation of Three-Dimensional Seismic Data (Ch. 6: Bright Spots & DHIs). SEG/AAPG."],
        ),
        "seis.detect.horizon_closures" => doc(
            "Detects 4-way structural closures (anticlinal domes) on interpreted horizons via topological spill-point flood fill, emitting closed spill polygons.",
            "Local minima in TWT/depth (structural crests) flooded downward until saddle/spill-point overflow; relief = z_spill − z_crest.",
            "Directly maps drillable structural traps, trap area, and gross relief for prospect volumetrics.",
            &["Tearpock, D. J., & Bischke, R. E. (2002). Applied Subsurface Geological Mapping (2nd ed.). Prentice Hall."],
        ),
        "seis.detect.extract_geobodies" => doc(
            "6-connected 3D voxel connected-component extraction above an amplitude/attribute threshold with Gross Rock Volume (GRV) calculation.",
            "GRV = N_voxels · Δil_m · Δxl_m · Δz_m   (ranked by voxel volume & peak SNR)",
            "Isolates bright-spot reservoirs, sand channels, reefs, or salt bodies into 3D Surface-Nets meshes for volumetric estimation.",
            &["Dorn, G. A., & James, H. E. (2005). Automatic geobody extraction from 3D seismic attributes. SEG."],
        ),
        "seis.detect.structure_scan" => doc(
            "Flexible multi-mode 3D anomaly scanner (bright spots, soft kicks, hard peaks, high/low attribute zones) with optional polygon masking.",
            "Thresholding by ±k·σ over active volume → 3D connected components → ranked Geobody3D + GeologicalStructure entries.",
            "Use 'Low Attribute Value' on Coherence/Chaos cubes to isolate faults/salt, or 'Negative Soft Kick' on zero-phase seismic for Class III gas sands.",
            &["Brown, A. R. (2011). Interpretation of Three-Dimensional Seismic Data. SEG/AAPG."],
        ),
        "seis.detect.discovery_scan" => doc(
            "Autonomous multi-evidence screening combining seismic amplitudes, interpreted horizons, and wells to propose ranked GeologicalHypotheses.",
            "Multi-factor scoring across amplitude SNR, horizon conformance, structural relief, and well proximity.",
            "Populates the human-in-the-loop staging queue where interpreters accept or reject proposed leads.",
            &["SeisTect Autonomous Discovery Engine."],
        ),
        "seis.detect.extract_channels" => doc(
            "Falsification-gated 3D fluvial/submarine channel & incised-valley detector combining per-Z-normalized Sweetness, Most-Negative Curvature, and Coherence bank contrast with 2D PCA elongation & thalweg sinuosity oracles.",
            "S_chan(il,xl,z) = 0.72·z_Sweet(z) + 0.28·z_kneg(z) + edge_Coh;   Sinuosity = L_thalweg / L_straight;   Aspect = √(λ₁ / λ₂) ≥ 1.8",
            "Automatically extracts thin, elongated channel geobodies and ordered 3D thalweg centerlines while rejecting flat regional sheet reflectors, vertical faults, and circular blobs.",
            &[
                "Hart, B. S. (2008). Channel detection in 3-D seismic data using sweetness. AAPG Bulletin, 92(6), 733–742.",
                "Chopra, S., & Marfurt, K. J. (2007). Seismic Attributes for Prospect Identification and Reservoir Characterization. SEG.",
            ],
        ),
        "seis.detect.full_survey_pipeline" => doc(
            "One-click, closed-loop, self-improving 8-stage 3-domain seismic interpretation: (0) Spectrum QC + kx-ky Footprint Audit/Notch + Hale SOF Diffusion → (1) GST Dip/Coherence + 360° FaultLikelihood + OSV + Unconformity Likelihood → (2) Fault Skinning + Salt + Wu & Hale 3D Unfaulting → (3) Polarity-Independent Unconformities → (4) Unconformity-Bounded MHE Multi-Horizon Stack + Exact Re-Faulting → (5) Constrained Global RGT Flattening → (6) Flattened Multi-Scale Frangi Vesselness + Closed Bank-to-Bank Channel Polygons + RGT⁻¹ Restoration → (7) Closures, Gated Gas DHIs, Well-Top Auto-Tie, Multi-Oracle Score Q & Monotonic Tier-1 Self-Improvement.",
            "Original → Unfaulted (U_fault) → Flattened/Wheeler (RGT) → Original (U_fault⁻¹ ∘ RGT⁻¹)\nQ = 100 · (0.35·S_fw + 0.15·S_flt + 0.10·S_unc + 0.15·S_unf + 0.15·S_rgt + 0.10·S_ch);   accept patch iff Q_after > Q_before + 0.25",
            "Best 1-click starting point on any 3D survey — executes all 8 stages with stage-cached partial re-runs and strict monotonic rollback under one cancellable Job & Undo checkpoint, automatically using Pure-Mojo ABI v3 kernels when loaded.",
            &[
                "Hale, D. (2009). Structure-oriented smoothing and semblance. CWP-635.",
                "Wu, X., & Hale, D. (2015). Horizon volumes with interpreted constraints & Unconformity likelihood. Geophysics, 80(2).",
                "Wu, X., & Hale, D. (2016). 3D seismic image processing for unfaulting and unfolding. Geophysics, 81(2), IM35–IM47.",
                "Wu, X., & Fomel, S. (2018). Automatic fault interpretation with optimal surface voting. Geophysics, 83(5), O67–O82.",
                "Wu, X., & Hale, D. (2016). Automatically interpreting all horizons simultaneously (MHE). Geophysics.",
                "Frangi, A. F., et al. (1998). Multiscale vessel enhancement filtering. MICCAI, 130–137.",
            ],
        ),
        "seis.ml.pca" => doc(
            "Multi-Attribute Principal Component Analysis: compresses correlated seismic attributes into 3 orthogonal Principal Component cubes (PC1, PC2, PC3).",
            "Z_j = (A_j − μ_j) / σ_j;   Σ = (1/N)·ZᵀZ = V·Λ·Vᵀ\nPC_k = Z · v_k   (sorted by explained variance λ₁ ≥ λ₂ ≥ λ₃)",
            "Eliminates redundancy across Envelope, InstFreq, Coherence, Curvature, and Chaos. Load PC1/PC2/PC3 as R/G/B to visualize multi-attribute geology in a single image.",
            &[
                "Guo, H., Marfurt, K. J., & Liu, J. (2009). Principal component spectral analysis. Geophysics, 74(4), P35–P43.",
                "Roden, R., Smith, T., & Sacrey, D. (2015). Geologic pattern recognition from seismic attributes: Principal component analysis and self-organizing maps. Interpretation, 3(4), SAE59–SAE83.",
            ],
        ),
        "seis.ml.seismic_facies" => doc(
            "Unsupervised Seismic Facies Classification using a topological Self-Organizing Map (SOM) or K-Means over standardized multi-attribute feature vectors.",
            "SOM BMU: c* = argmin_k ‖x − w_k‖₂\nUpdate: w_k ← w_k + η(t)·exp(−d_grid(k, c*)² / 2σ(t)²)·(x − w_k)",
            "Segments a 3D volume into discrete depositional facies classes (channels, levees, basin-floor fans, MTCs, shales) with similar facies assigned neighboring color indices.",
            &[
                "Kohonen, T. (1990). The self-organizing map. Proceedings of the IEEE, 78(9), 1464–1480.",
                "Roden, R., Smith, T., & Sacrey, D. (2015). Interpretation, 3(4), SAE59–SAE83.",
                "Coléou, T., Poupon, M., & Azbel, K. (2003). Unsupervised seismic facies classification: A review and comparison of techniques. The Leading Edge, 22(10), 942–951.",
            ],
        ),

        // =========================================================================
        // QUALITY CONTROL, WELL-TIE & FORWARD MODELING
        // =========================================================================
        "seis.qc.spectrum" => doc(
            "Measures global FFT amplitude spectrum, dominant frequency, −15 dB usable bandwidth, octave span, DC leakage, and optimal non-harmonic RGB spread.",
            "S(f) = mean_{traces} |FFT[x(t)]|\nBW = [f_low, f_high] where 20·log₁₀(S(f)/S_max) ≥ −15 dB;  Octaves = log₂(f_high / f_low)",
            "Run first on every new survey to pick valid Bandpass, Spectral Whitening, and GSD RGB frequencies strictly inside the true signal bandwidth.",
            &["Yilmaz, Ö. (2001). Seismic Data Analysis. SEG."],
        ),
        "seis.qc.verify_horizon" => doc(
            "Quantitative Horizon Integrity Oracle checking spatial coverage, trace-to-trace waveform correlation (cycle-skips), horizon crossings, and well-marker misties.",
            "Score = weighted combination of coverage, mean neighbor waveform r, crossing-free fraction, and well-top mistie RMS.",
            "Use after auto-tracking or gridding to prove a horizon is geologically consistent before building RGT or volumetrics.",
            &["SeisTect Quantitative Verification Framework."],
        ),
        "seis.qc.verify_well_tie" => doc(
            "Well-to-Seismic Tie Oracle computing AI/reflectivity synthetic seismograms (Ricker convolution) and measuring optimal constant-lag cross-correlation.",
            "AI = V_p · ρ;   r_i = (AI_{i+1} − AI_i) / (AI_{i+1} + AI_i)\nsyn(t) = r(t) * Ricker(f₀);   corr(τ) = NCC(syn(t − τ), x_well(t))",
            "Verify bulk time shift and polarity before picking formation-top horizons; run SDTW Well-Tie when velocity drift varies with depth.",
            &["White, R. E., & Simm, R. (2003). Tutorial: Good practice in well ties. First Break, 21(10), 75–83."],
        ),
        "seis.interp.dtw_well_tie" => doc(
            "Smooth Dynamic Time Warping (SDTW) Automated Well-Tie: computes the optimal non-stationary stretch/squeeze lag curve u(z) aligning synthetic and seismic traces.",
            "Minimize Σ_i |syn(i) − x(i + u_i)|²   subject to |u_i − u_{i−1}| ≤ 1/b  (strain / drift constraint)\nSolved globally via dynamic programming with band-limited lag bounds [−L, +L].",
            "Corrects depth-varying sonic/check-shot velocity drift automatically without overfitting noise, comparing unwarped vs. warped correlation and maximum interval velocity stretch.",
            &[
                "Hale, D. (2013). Dynamic warping of seismic images. Geophysics, 78(2), S105–S115.",
                "Muñoz, A., & Hale, D. (2015). Automatic simultaneous multiple well ties. Geophysics, 80(5), IM45–IM51.",
            ],
        ),
        "seis.qc.verify_rgt" => doc(
            "Streams through an RGT volume out-of-core to measure vertical monotonicity violations and horizon-isochron flatness.",
            "Violation % = fraction of samples where RGT(z + 1) ≤ RGT(z)\nHorizon flatness = std(RGT along each interpreted horizon).",
            "A valid RGT cube must be strictly monotonic vertically (0% inversions) so Wheeler chronostratigraphic slicing is single-valued.",
            &["Stark, T. J. (2004). The Leading Edge, 23(9), 928–932."],
        ),
        "seis.qc.frequency_sweep" => doc(
            "1D Ricker wavelet frequency-sweep forward model at a wellbore quantifying thin-bed tuning peak and Type A/B/C vertical resolvability limits.",
            "Sweep f₀ ∈ [f_min, f_max]: syn(t; f₀) = r_well(t) * Ricker(f₀)\nWidess tuning limit: h_tune = V_p / (4 · f_dom)",
            "Reveals which target frequencies best resolve reservoir top vs. base before configuring Spectral Decomposition or RGB blending.",
            &["Widess, M. B. (1973). How thin is a thin bed? Geophysics, 38(6), 1176–1180."],
        ),
        "seis.interp.auto_stratigraphy" => doc(
            "Unconformity-first chronostratigraphic horizon auto-interpretation with explicit termination classification and conformable-only dropout healing.",
            "Angular discordance: θ_disc(z) = arccos(|n_bed(z−Δ) · n_bed(z+Δ)|)\nMin vertical spacing: Δz_min ≥ 1.6 · (1 / (2 · f_dom · Δt))",
            "Detects erosional unconformities and onlap surfaces first, tracks conformable markers bounded by 3D fault meshes and unconformities, classifies every termination (fault cutoff, truncation, onlap, pinchout, dropout), and selectively heals only conformable noise holes.",
            &[
                "Mitchum, R. M., Vail, P. R., & Sangree, J. B. (1977). Seismic stratigraphy and global changes of sea level. AAPG Memoir 26, 117–133.",
                "Marfurt, K. J., & Rich, J. (2010). Beyond curvature — volumetric estimates of reflector rotation and convergence. SEG Technical Program Expanded Abstracts.",
            ],
        ),
        "seis.qc.framework_oracle" => doc(
            "Global structural and stratigraphic consistency oracle cross-validating all faults, horizons, cutoffs, and cross-fault waveform ties.",
            "Fault-vs-bedding separation: θ_cross = arccos(|n_fault · n_bed|) ≥ 22°\nPlanarity: √(λ₃ / λ₂) ≤ 0.40,  Cross-block tie: r(FW, HW) ≥ 0.45",
            "Audits an entire interpretation to catch dipping beds mislabeled as faults, illegal horizon crossings, inconsistent normal/reverse fault throws, and weak cross-fault horizon correlations before generating geological conclusions.",
            &[
                "Hale, D. (2013). Methods to compute fault images, extract fault surfaces, and estimate fault throws from 3D seismic images. Geophysics, 78(2), O33–O43.",
                "Bond, C. E., Gibbs, A. D., Shipton, Z. K., & Jones, S. (2007). What do you think this is? Conceptual uncertainty in geoscience interpretation. GSA Today, 17(11), 4–10.",
            ],
        ),
        "seis.dag.execute" => doc(
            "Executes an arbitrary Directed Acyclic Graph (DAG) of registered 3D BrickKernels (Rust CPU, wgpu GPU, built-in Mojo, and hot-loaded agent Mojo plugins) tile-fused in a single bounded-memory streaming pass.",
            "Halo_total = Σ_k Halo(op_k);   Brick_out(b) = (op_m ∘ … ∘ op_1)(Read(b ⊕ Halo_total))[core]",
            "Chains seismic conditioning, custom Mojo filters, and structural/stratigraphic attributes without writing intermediate full-volume cubes to RAM or disk, preserving exact stencil boundaries.",
            &[
                "Ragan-Kelley, J., et al. (2013). Halide: A language and compiler for optimizing parallelism, locality, and recomputation in image processing pipelines. ACM PLDI, 519–530.",
                "SeisTect Unified Operator ABI v3 & Tile-Fused Streaming Engine.",
            ],
        ),
        "seis.interp.extract_from_volume" => doc(
            "Kernel-to-Interpretation bridge converting any computed 3D attribute, fused DAG volume, or agent-authored Mojo probability cube into ranked 3D Geobodies, closed horizontal perimeter polygons, GeologicalStructures, and a GeologicalHypothesis.",
            "Score(x) = (v(x) − μ) / σ  (or raw threshold);   C_k = 6-connected components of {x : Score(x) ≥ τ};   GRV_k = |C_k| · Δx · Δy · Δz",
            "Turns bespoke attribute filters or custom Mojo detectors directly into inspectable 3D geobodies, crisp perimeter-tube outlines, and oracle-trackable proposed interpretations.",
            &[
                "Chopra, S., & Marfurt, K. J. (2007). Seismic Attributes for Prospect Identification and Reservoir Characterization. SEG Geophysical Developments Series No. 11.",
                "Hale, D. (2013). Methods to compute fault images, extract fault surfaces, and estimate fault throws from 3D seismic images. Geophysics, 78(2), O33–O43.",
            ],
        ),
        "seis.qc.data_health_scan" => doc(
            "Bounded-memory pre-interpretation Seismic Data Health & Conditioning Diagnostic scanning bandwidth, statistical phase rotation (kurtosis maximization), AGC vs. true-amplitude gain normalization, inline/crossline acquisition footprint striping, trace-to-trace SNR, and top/bottom mute bounds.",
            "CV_RMS = σ(RMS_win) / μ(RMS_win);   φ* = argmax_φ Kurtosis(x·cos φ + H[x]·sin φ);   SNR_dB = 10·log₁₀(r̄ / (1 − r̄))",
            "Run before full-survey interpretation to catch AGC-normalized cubes (preventing false uncalibrated bright-spot claims), diagnose phase rotation or acquisition footprint, and optionally launch an auto-selected tile-fused conditioning DAG.",
            &[
                "Levy, S., & Oldenburg, D. W. (1987). Automatic phase correction of common-midpoint stacked data. Geophysics, 52(1), 51–59.",
                "Marfurt, K. J., Scheet, R. M., Sharp, J. A., & Harper, M. G. (1998). Suppression of the acquisition footprint for seismic sequence attribute mapping. Geophysics, 63(3), 1024–1035.",
            ],
        ),
        "seis.interp.retrack_horizon_roi" => doc(
            "Localized Surgical Horizon Re-Tracking: re-tracks a target horizon strictly inside a bounding box or polygon ROI by reading only the local .sbrk sub-brick, respecting 3D fault barriers, feathering open edges, and automatically recording a signed ΔZ surface diff snapshot.",
            "z*(i, x) = argmax_{z ∈ [z_nb − d, z_nb + d]} NCC(T_{src}(z_nb), T_{i,x}(z))   subject to (i, x) ∈ ROI \\ FaultBarriers",
            "Repairs localized cycle skips, noisy holes, or cross-fault misties in milliseconds without disturbing verified picks outside the ROI or re-running the full survey.",
            &[
                "Dorn, G. A. (1998). Modern 3-D seismic interpretation. The Leading Edge, 17(9), 1262–1272.",
                "Wu, X., & Hale, D. (2015). Horizon volumes with interpreted constraints. Geophysics, 80(2), IM21–IM33.",
            ],
        ),
        "seis.interp.refine_geobody_active_contour" => doc(
            "3D Narrow-Band Core-to-Envelope Active-Contour Geobody Refinement: evolves a verified inner geobody core (e.g., an hourglass-pinched salt diapir core) outward toward the bright coherent boundary reflector envelope with 3D mean-curvature regularization and upper ceiling locks.",
            "∂Ω/∂t = [Aff(coh, env) − κ_3D(nb < 2)] · n̂   with Dirichlet stop at Top-Salt reflector (coh ≥ τ_wall ∧ env ≥ E_wall) and z ≥ z_ceil",
            "Lifts salt-flank and chaotic-geobody recall toward the true acoustic envelope without leaking back upward into severed gas chimneys or unilluminated lateral survey shadows.",
            &[
                "Chan, T. F., & Vese, L. A. (2001). Active contours without edges. IEEE Transactions on Image Processing, 10(2), 266–277.",
                "Halpert, A., Clapp, R. G., & Biondi, B. (2014). Salt delineation via interpreter-guided 3D seismic image segmentation. Interpretation, 2(2), T79–T88.",
            ],
        ),
        "seis.well.synthetic_tie" => doc(
            "Interactive Well-Tie & Synthetic Seismogram Studio: extracts statistical (averaged local seismic spectrum), deterministic (regularized Wiener), or analytic Ricker wavelets, synthesizes acoustic-impedance reflectivity synthetics, jointly optimizes bulk shift and constant phase rotation via Hilbert analytic rotation, and performs strain-bounded smooth stretch/squeeze T-D calibration.",
            "AI = V_p · ρ;   RC_i = (AI_{i+1} − AI_i)/(AI_{i+1} + AI_i);   s_φ(t) = (w * RC)(t) cos φ + H[w * RC](t) sin φ;   |d(Δt)/dt| ≤ ε_max",
            "Establishes quantitative phase, polarity, and time-depth calibration between wireline wells and 3D seismic volumes before horizon picking or AVO fluid interpretation.",
            &[
                "White, R. E., & Simm, R. (2003). Tutorial: Good practice in well ties. First Break, 21(10), 75–83.",
                "Herrera, R. H., Fomel, S., & van der Baan, M. (2014). Automatic approaches for seismic to well tying. Interpretation, 2(2), SD9–SD17.",
            ],
        ),
        "seis.avo.shuey_attributes" => doc(
            "Multi-Angle Stack Shuey 2-Term Linearized AVO Inversion: streams 2 or 3 co-registered angle stacks (Near, optional Mid, Far) in bounded 64×64 brick columns to solve Intercept (I), Gradient (G), auto-calibrated background wet-trend Fluid Factor (FF = G − k_bg·I), Scaled Poisson's Ratio Change (I+G), and AVO Class I–IV volumes.",
            "R(θ) ≈ I + G · sin²(θ);   FF = G − k_bg · I;   PR = I + G;   Class III: I < −0.55σ_I ∧ G < −0.20σ_G ∧ |FF| ≥ τ·σ_FF",
            "Separates genuine hydrocarbon fluid anomalies (Class II/III/IV sands) from high-impedance lithology/carbonate streaks (Class I) and uncalibrated AGC amplitude artifacts.",
            &[
                "Shuey, R. T. (1985). A simplification of the Zoeppritz equations. Geophysics, 50(4), 609–614.",
                "Castagna, J. P., Swan, H. W., & Foster, D. J. (1998). Framework for AVO gradient and intercept interpretation. Geophysics, 63(3), 948–956.",
                "Rutherford, S. R., & Williams, R. H. (1989). Amplitude-versus-offset variations in gas sands. Geophysics, 54(6), 680–688.",
            ],
        ),
        "seis.avo.synthesize_angle_stacks" => doc(
            "Generates a physically calibrated 3-angle synthetic seismic stack suite (Near 10°, Mid 22°, Far 35°) obeying Shuey's equation with a Castagna wet mudrock background trend plus embedded Class III gas sand, Class I tight carbonate, and Class II phase-reversal anomalies.",
            "R(θ_k) = I(x,y,z) + G(x,y,z) · sin²(θ_k),   θ ∈ {10°, 22°, 35°},   G_bg ≈ −1.1 · I_bg",
            "Provides a deterministic multi-angle benchmark suite for verifying AVO Intercept/Gradient inversion, Fluid Factor calibration, and Class I–IV discrimination.",
            &[
                "Shuey, R. T. (1985). A simplification of the Zoeppritz equations. Geophysics, 50(4), 609–614.",
                "Castagna, J. P., & Swan, H. W. (1997). Principles of AVO crossplotting. The Leading Edge, 16(4), 337–344.",
            ],
        ),
        "seis.strat.termination_classify" => doc(
            "3D Seismic-Stratigraphic Termination & Paraconformity Classifier: computes angular convergence between bedding dip and interpreted horizons immediately above and below each surface to classify Onlap, Downlap, Erosional Truncation, and Toplap, generates a 3D signed Termination Density cube, and auto-promotes low-angle downlap/onlap paraconformities to sequence boundaries.",
            "θ_above = arccos(|n_bed(z−δ) · n_hor|);   Downlap: θ_above ≥ θ_min ∧ |p_above| > |∇h|;   Onlap: θ_above ≥ θ_min ∧ |∇h| > |p_above|",
            "Identifies prograding clinoform downlap surfaces (such as the Mid-Miocene Unconformity) and transgressive onlap bases purely from reflector geometry without hardcoding depths or basins.",
            &[
                "Mitchum, R. M., Vail, P. R., & Sangree, J. B. (1977). Seismic stratigraphy and global changes of sea level, Part 6. AAPG Memoir 26, 117–133.",
                "Stark, T. J. (2004). Relative geologic time (age) volumes — Relating every seismic sample to a geologically reasonable horizon. The Leading Edge, 23(9), 928–932.",
            ],
        ),
        "seis.qc.visual_critique" => doc(
            "Automated Visual & Geometric Interpretation Critique Suite: audits all horizons, faults, polygons, and geobodies for visual/geometric defects (staircase roughness, localized cycle-jump spikes away from faults, detached orphan fault fragments, unclosed polygons) and emits ready-to-run surgical repair proposals plus VLM critique context.",
            "∇²z(i,x) = z(i,x) − ¼[z(i±1,x) + z(i,x±1)];   CycleSkip: |∇²z| ≥ max(2.25, 5·μ_{|∇²z|}) away from faults",
            "Closes the self-improving agent loop by turning geometric and visual inspection defects directly into localized surgical re-tracking or fault-aware smoothing actions.",
            &[
                "Bond, C. E., Gibbs, A. D., Shipton, Z. K., & Jones, S. (2007). Conceptual uncertainty in geoscience interpretation. GSA Today, 17(11), 4–10.",
                "Dorn, G. A. (1998). Modern 3-D seismic interpretation. The Leading Edge, 17(9), 1262–1272.",
            ],
        ),
        _ => return None,
    };
    Some(entry)
}
