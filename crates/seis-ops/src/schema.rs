use std::collections::BTreeMap;
use std::fmt;
use std::hash::{Hash, Hasher};

use seis_core::ColormapPreset;
use seis_io::VolumeRole;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::OpError;

/// Stable namespaced operator identifier (e.g. `"seis.attrib.similarity"`, `"mojo.custom.agc"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OperatorId(pub String);

impl OperatorId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl fmt::Display for OperatorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for OperatorId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

impl From<String> for OperatorId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

/// Compute backend implementation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    RustCpu,
    WgpuCompute,
    MojoCpu,
    MojoGpu,
    Subprocess,
}

impl BackendKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::RustCpu => "Rust CPU",
            Self::WgpuCompute => "wgpu GPU",
            Self::MojoCpu => "Mojo CPU",
            Self::MojoGpu => "Mojo GPU",
            Self::Subprocess => "External Process",
        }
    }

    /// Default selection priority when `BackendPolicy::AutoFastest` is active.
    pub fn default_priority(self) -> u32 {
        match self {
            Self::MojoGpu => 400,
            Self::WgpuCompute => 300,
            Self::MojoCpu => 250,
            Self::RustCpu => 100,
            Self::Subprocess => 50,
        }
    }
}

/// High-level functional grouping used by Command Palette, Inspector, and MCP discovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperatorCategory {
    AmplitudeEnergy,
    FrequencyWaveform,
    GeometryContinuity,
    Conditioning,
    Structural,
    Surface,
    Flattening,
    Detection,
    MachineLearning,
    WellLogs,
    QualityControl,
    Io,
    Custom,
}

impl OperatorCategory {
    pub fn label(self) -> &'static str {
        match self {
            Self::AmplitudeEnergy => "Amplitude / Energy",
            Self::FrequencyWaveform => "Frequency / Waveform",
            Self::GeometryContinuity => "Geometry / Continuity",
            Self::Conditioning => "Conditioning & Resolution",
            Self::Structural => "Structural / Faults",
            Self::Surface => "Horizons & Surfaces",
            Self::Flattening => "3D Flattening & RGT",
            Self::Detection => "Geobodies & Detection",
            Self::MachineLearning => "ML & Quantitative Interp",
            Self::WellLogs => "Wells & Rock Physics",
            Self::QualityControl => "QC & Oracles",
            Self::Io => "Import / Export",
            Self::Custom => "Custom Kernel",
        }
    }
}

/// 4-tier safety classification shared across desktop Read-Only lock, Undo stack, and MCP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SafetyTier {
    /// Pure read / stats / query / oracle verification.
    ReadOnly,
    /// Visual navigation, camera, slice focus, spotlighting, display toggles.
    UiNavigation,
    /// Reversible interpretation or derived-attribute mutation (checkpointed in Undo stack).
    InterpretationEdit,
    /// Object deletion, disk export/save, or external side effects.
    DestructiveOrDisk,
}

/// Scheduling lane class for `JobManager`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobClass {
    /// Fast jobs (QC, horizon gridding, cutoffs, compile) that run concurrently (up to 2-4 lanes).
    InteractiveFast,
    /// Full-cube compute / flattening / discovery jobs serialized (1 active) to protect RAM/disk.
    ComputeHeavy,
    /// Streaming SEG-Y import / export lane (1 active).
    IoStreaming,
}

/// Data domain carried by an operator input or output port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortKind {
    #[serde(rename = "volume3d", alias = "volume3_d")]
    Volume3D,
    #[serde(rename = "grid2d", alias = "grid2_d")]
    Grid2D,
    Horizon,
    FaultSet,
    Polygon,
    Well,
    Geobodies,
    ReportJson,
}

/// Named typed input/output slot descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortSpec {
    pub key: String,
    pub label: String,
    pub kind: PortKind,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub default_role: Option<VolumeRole>,
    #[serde(default)]
    pub default_colormap: Option<ColormapPreset>,
    #[serde(default)]
    pub symmetric: Option<bool>,
}

impl PortSpec {
    pub fn volume(key: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            kind: PortKind::Volume3D,
            optional: false,
            default_role: Some(VolumeRole::Attribute),
            default_colormap: None,
            symmetric: None,
        }
    }

    pub fn volume_styled(
        key: impl Into<String>,
        label: impl Into<String>,
        role: VolumeRole,
        colormap: ColormapPreset,
        symmetric: bool,
    ) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            kind: PortKind::Volume3D,
            optional: false,
            default_role: Some(role),
            default_colormap: Some(colormap),
            symmetric: Some(symmetric),
        }
    }

    pub fn optional_port(mut self) -> Self {
        self.optional = true;
        self
    }
}

/// Execution scheduling model declared by an operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExecutionHint {
    Pointwise,
    #[serde(rename = "stencil3d", alias = "stencil3_d")]
    Stencil3D {
        il_pad: usize,
        xl_pad: usize,
        z_pad: usize,
    },
    TraceColumn {
        il_pad: usize,
        xl_pad: usize,
    },
    #[serde(rename = "surface2d", alias = "surface2_d")]
    Surface2D,
    GlobalVolume,
}

impl ExecutionHint {
    pub fn supports_live_slice(self) -> bool {
        matches!(
            self,
            Self::Pointwise | Self::Stencil3D { .. } | Self::TraceColumn { .. }
        )
    }
}

/// Default visualization hints for single-output operators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayHints {
    pub colormap: ColormapPreset,
    pub symmetric: bool,
    pub role: VolumeRole,
    #[serde(default)]
    pub accent_hex: Option<u32>,
}

impl Default for DisplayHints {
    fn default() -> Self {
        Self {
            colormap: ColormapPreset::Viridis,
            symmetric: false,
            role: VolumeRole::Attribute,
            accent_hex: None,
        }
    }
}

/// Choice entry for an `Enum` parameter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumChoice {
    pub value: String,
    pub label: String,
}

impl EnumChoice {
    pub fn new(value: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            label: label.into(),
        }
    }
}

/// Typed schema for a single operator parameter (drives UI widgets, clamping, and MCP JSON Schema).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ParamKind {
    Float {
        default: f32,
        min: f32,
        max: f32,
        #[serde(default)]
        step: Option<f32>,
        #[serde(default)]
        unit: Option<String>,
    },
    Int {
        default: i64,
        min: i64,
        max: i64,
        #[serde(default)]
        unit: Option<String>,
    },
    Bool {
        default: bool,
    },
    Enum {
        default: String,
        choices: Vec<EnumChoice>,
    },
    String {
        #[serde(default)]
        default: String,
        #[serde(default)]
        optional: bool,
    },
    RangeF32 {
        default: [f32; 2],
        min: f32,
        max: f32,
        #[serde(default)]
        unit: Option<String>,
    },
}

/// Parameter descriptor exposed by any Rust, wgpu, or Mojo operator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamSpec {
    pub key: String,
    pub label: String,
    #[serde(default)]
    pub description: String,
    #[serde(flatten)]
    pub kind: ParamKind,
    #[serde(default)]
    pub advanced: bool,
}

impl ParamSpec {
    pub fn float(
        key: impl Into<String>,
        label: impl Into<String>,
        default: f32,
        min: f32,
        max: f32,
    ) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            description: String::new(),
            kind: ParamKind::Float {
                default,
                min,
                max,
                step: None,
                unit: None,
            },
            advanced: false,
        }
    }

    pub fn int(
        key: impl Into<String>,
        label: impl Into<String>,
        default: i64,
        min: i64,
        max: i64,
    ) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            description: String::new(),
            kind: ParamKind::Int {
                default,
                min,
                max,
                unit: None,
            },
            advanced: false,
        }
    }

    pub fn bool(key: impl Into<String>, label: impl Into<String>, default: bool) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            description: String::new(),
            kind: ParamKind::Bool { default },
            advanced: false,
        }
    }

    pub fn enumeration(
        key: impl Into<String>,
        label: impl Into<String>,
        default: impl Into<String>,
        choices: Vec<EnumChoice>,
    ) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            description: String::new(),
            kind: ParamKind::Enum {
                default: default.into(),
                choices,
            },
            advanced: false,
        }
    }

    pub fn string(
        key: impl Into<String>,
        label: impl Into<String>,
        default: impl Into<String>,
        optional: bool,
    ) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            description: String::new(),
            kind: ParamKind::String {
                default: default.into(),
                optional,
            },
            advanced: false,
        }
    }

    pub fn with_desc(mut self, desc: impl Into<String>) -> Self {
        self.description = desc.into();
        self
    }

    pub fn with_unit(mut self, unit: impl Into<String>) -> Self {
        let u = Some(unit.into());
        match &mut self.kind {
            ParamKind::Float { unit: slot, .. }
            | ParamKind::Int { unit: slot, .. }
            | ParamKind::RangeF32 { unit: slot, .. } => *slot = u,
            _ => {}
        }
        self
    }

    pub fn advanced(mut self) -> Self {
        self.advanced = true;
        self
    }

    pub fn default_value(&self) -> ParamValue {
        match &self.kind {
            ParamKind::Float { default, .. } => ParamValue::Float(*default),
            ParamKind::Int { default, .. } => ParamValue::Int(*default),
            ParamKind::Bool { default } => ParamValue::Bool(*default),
            ParamKind::Enum { default, .. } => ParamValue::Enum(default.clone()),
            ParamKind::String { default, .. } => ParamValue::String(default.clone()),
            ParamKind::RangeF32 { default, .. } => ParamValue::RangeF32(*default),
        }
    }

    pub fn to_json_schema(&self) -> Value {
        let mut obj = Map::new();
        if !self.description.is_empty() {
            obj.insert("description".into(), json!(self.description));
        } else {
            obj.insert("description".into(), json!(self.label));
        }
        match &self.kind {
            ParamKind::Float {
                default, min, max, ..
            } => {
                obj.insert("type".into(), json!("number"));
                obj.insert("default".into(), json!(default));
                obj.insert("minimum".into(), json!(min));
                obj.insert("maximum".into(), json!(max));
            }
            ParamKind::Int {
                default, min, max, ..
            } => {
                obj.insert("type".into(), json!("integer"));
                obj.insert("default".into(), json!(default));
                obj.insert("minimum".into(), json!(min));
                obj.insert("maximum".into(), json!(max));
            }
            ParamKind::Bool { default } => {
                obj.insert("type".into(), json!("boolean"));
                obj.insert("default".into(), json!(default));
            }
            ParamKind::Enum { default, choices } => {
                obj.insert("type".into(), json!("string"));
                obj.insert("default".into(), json!(default));
                let vals: Vec<&str> = choices.iter().map(|c| c.value.as_str()).collect();
                obj.insert("enum".into(), json!(vals));
            }
            ParamKind::String { default, .. } => {
                obj.insert("type".into(), json!("string"));
                obj.insert("default".into(), json!(default));
            }
            ParamKind::RangeF32 {
                default, min, max, ..
            } => {
                obj.insert("type".into(), json!("array"));
                obj.insert(
                    "items".into(),
                    json!({ "type": "number", "minimum": min, "maximum": max }),
                );
                obj.insert("minItems".into(), json!(2));
                obj.insert("maxItems".into(), json!(2));
                obj.insert("default".into(), json!(default));
            }
        }
        Value::Object(obj)
    }
}

/// Concrete runtime value for a single parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ParamValue {
    Bool(bool),
    Int(i64),
    Float(f32),
    RangeF32([f32; 2]),
    Enum(String),
    String(String),
}

impl ParamValue {
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::Float(v) => Some(v),
            Self::Int(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int(v) => Some(v),
            Self::Float(v) => Some(v.round() as i64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_i64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            Self::Int(i) => Some(i != 0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Enum(s) | Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_range_f32(&self) -> Option<[f32; 2]> {
        match *self {
            Self::RangeF32(r) => Some(r),
            _ => None,
        }
    }

    fn hash_canonical<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Bool(b) => {
                0u8.hash(state);
                b.hash(state);
            }
            Self::Int(i) => {
                1u8.hash(state);
                i.hash(state);
            }
            Self::Float(f) => {
                2u8.hash(state);
                f.to_bits().hash(state);
            }
            Self::RangeF32([a, b]) => {
                3u8.hash(state);
                a.to_bits().hash(state);
                b.to_bits().hash(state);
            }
            Self::Enum(s) => {
                4u8.hash(state);
                s.hash(state);
            }
            Self::String(s) => {
                5u8.hash(state);
                s.hash(state);
            }
        }
    }
}

/// Deterministic ordered map of operator parameter values with schema validation,
/// clamping, JSON interop, and stable hashing for slice/LRU cache keys.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ParamMap {
    values: BTreeMap<String, ParamValue>,
}

impl ParamMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn defaults_for(specs: &[ParamSpec]) -> Self {
        let mut map = Self::new();
        for s in specs {
            map.values.insert(s.key.clone(), s.default_value());
        }
        map
    }

    pub fn with(mut self, key: impl Into<String>, value: ParamValue) -> Self {
        self.values.insert(key.into(), value);
        self
    }

    pub fn insert(&mut self, key: impl Into<String>, value: ParamValue) {
        self.values.insert(key.into(), value);
    }

    pub fn get(&self, key: &str) -> Option<&ParamValue> {
        self.values.get(key)
    }

    pub fn get_f32(&self, key: &str, default: f32) -> f32 {
        self.values
            .get(key)
            .and_then(ParamValue::as_f32)
            .unwrap_or(default)
    }

    pub fn get_i64(&self, key: &str, default: i64) -> i64 {
        self.values
            .get(key)
            .and_then(ParamValue::as_i64)
            .unwrap_or(default)
    }

    pub fn get_usize(&self, key: &str, default: usize) -> usize {
        self.values
            .get(key)
            .and_then(ParamValue::as_usize)
            .unwrap_or(default)
    }

    pub fn get_bool(&self, key: &str, default: bool) -> bool {
        self.values
            .get(key)
            .and_then(ParamValue::as_bool)
            .unwrap_or(default)
    }

    pub fn get_str<'a>(&'a self, key: &str, default: &'a str) -> &'a str {
        self.values
            .get(key)
            .and_then(ParamValue::as_str)
            .unwrap_or(default)
    }

    pub fn get_range_f32(&self, key: &str, default: [f32; 2]) -> [f32; 2] {
        self.values
            .get(key)
            .and_then(ParamValue::as_range_f32)
            .unwrap_or(default)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &ParamValue)> {
        self.values.iter()
    }

    /// Parse a JSON object against `specs`, filling defaults and validating/clamping bounds.
    pub fn from_json_validated(json_obj: &Value, specs: &[ParamSpec]) -> Result<Self, OpError> {
        let mut raw = Self::new();
        if let Some(map) = json_obj.as_object() {
            for (k, v) in map {
                if v.is_null() {
                    continue;
                }
                if let Some(b) = v.as_bool() {
                    raw.insert(k.clone(), ParamValue::Bool(b));
                } else if let Some(i) = v.as_i64() {
                    raw.insert(k.clone(), ParamValue::Int(i));
                } else if let Some(f) = v.as_f64() {
                    raw.insert(k.clone(), ParamValue::Float(f as f32));
                } else if let Some(s) = v.as_str() {
                    raw.insert(k.clone(), ParamValue::String(s.to_string()));
                } else if let Some(arr) = v.as_array()
                    && arr.len() == 2
                    && let (Some(a), Some(b)) = (arr[0].as_f64(), arr[1].as_f64())
                {
                    raw.insert(k.clone(), ParamValue::RangeF32([a as f32, b as f32]));
                }
            }
        }
        raw.resolve_against(specs)
    }

    /// Resolve defaults, coerce compatible numeric types, and clamp/validate against `specs`.
    pub fn resolve_against(&self, specs: &[ParamSpec]) -> Result<Self, OpError> {
        let mut out = Self::new();
        for spec in specs {
            let resolved = match self.values.get(&spec.key) {
                None => spec.default_value(),
                Some(val) => match &spec.kind {
                    ParamKind::Float { min, max, .. } => {
                        let v = val.as_f32().ok_or_else(|| OpError::InvalidParam {
                            key: spec.key.clone(),
                            message: "expected float".into(),
                        })?;
                        if !v.is_finite() {
                            return Err(OpError::InvalidParam {
                                key: spec.key.clone(),
                                message: "value must be finite".into(),
                            });
                        }
                        ParamValue::Float(v.clamp(*min, *max))
                    }
                    ParamKind::Int { min, max, .. } => {
                        let v = val.as_i64().ok_or_else(|| OpError::InvalidParam {
                            key: spec.key.clone(),
                            message: "expected integer".into(),
                        })?;
                        ParamValue::Int(v.clamp(*min, *max))
                    }
                    ParamKind::Bool { .. } => {
                        let b = val.as_bool().ok_or_else(|| OpError::InvalidParam {
                            key: spec.key.clone(),
                            message: "expected boolean".into(),
                        })?;
                        ParamValue::Bool(b)
                    }
                    ParamKind::Enum { choices, .. } => {
                        let s = val.as_str().ok_or_else(|| OpError::InvalidParam {
                            key: spec.key.clone(),
                            message: "expected enum string".into(),
                        })?;
                        let matched = choices
                            .iter()
                            .find(|c| c.value.eq_ignore_ascii_case(s))
                            .map(|c| c.value.clone())
                            .ok_or_else(|| OpError::InvalidParam {
                                key: spec.key.clone(),
                                message: format!(
                                    "unknown choice '{s}'; expected one of [{}]",
                                    choices
                                        .iter()
                                        .map(|c| c.value.as_str())
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                ),
                            })?;
                        ParamValue::Enum(matched)
                    }
                    ParamKind::String { optional, .. } => {
                        let s = val.as_str().ok_or_else(|| OpError::InvalidParam {
                            key: spec.key.clone(),
                            message: "expected string".into(),
                        })?;
                        if !*optional && s.trim().is_empty() {
                            return Err(OpError::InvalidParam {
                                key: spec.key.clone(),
                                message: "must not be empty".into(),
                            });
                        }
                        ParamValue::String(s.to_string())
                    }
                    ParamKind::RangeF32 { min, max, .. } => {
                        let [a, b] = val.as_range_f32().ok_or_else(|| OpError::InvalidParam {
                            key: spec.key.clone(),
                            message: "expected [min, max] pair".into(),
                        })?;
                        if !a.is_finite() || !b.is_finite() {
                            return Err(OpError::InvalidParam {
                                key: spec.key.clone(),
                                message: "range bounds must be finite".into(),
                            });
                        }
                        let lo = a.min(b).clamp(*min, *max);
                        let hi = a.max(b).clamp(lo, *max);
                        ParamValue::RangeF32([lo, hi])
                    }
                },
            };
            out.insert(spec.key.clone(), resolved);
        }
        // Preserve any extra caller keys (e.g. output_name) transparently.
        for (k, v) in &self.values {
            if !out.values.contains_key(k) {
                out.insert(k.clone(), v.clone());
            }
        }
        Ok(out)
    }

    /// Stable 64-bit hash usable in slice/attribute LRU cache keys.
    pub fn canonical_hash(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for (k, v) in &self.values {
            k.hash(&mut h);
            v.hash_canonical(&mut h);
        }
        h.finish()
    }
}

/// Optional mathematical documentation & peer-reviewed literature references attached to an
/// operator descriptor for non-intrusive "Learn more" UI cards and MCP metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AlgorithmDoc {
    /// Concise explanation of what geological/physical property the algorithm measures.
    #[serde(default)]
    pub overview: String,
    /// Mathematical formulation & variable definitions (clean Unicode math).
    #[serde(default)]
    pub formula: String,
    /// Practical interpretation tips, colormaps, and pitfalls/caveats.
    #[serde(default)]
    pub interpretation_guide: String,
    /// Peer-reviewed geophysical papers, textbooks, or SEG Wiki citations.
    #[serde(default)]
    pub references: Vec<String>,
}

/// Complete self-describing contract for any SeisTect operator (Rust, wgpu, Mojo, or External).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorDescriptor {
    pub id: OperatorId,
    #[serde(default = "default_version")]
    pub version: u32,
    pub name: String,
    pub category: OperatorCategory,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_safety")]
    pub safety_tier: SafetyTier,
    #[serde(default = "default_job_class")]
    pub job_class: JobClass,
    #[serde(default)]
    pub inputs: Vec<PortSpec>,
    #[serde(default)]
    pub outputs: Vec<PortSpec>,
    #[serde(default)]
    pub params: Vec<ParamSpec>,
    pub execution: ExecutionHint,
    #[serde(default)]
    pub display: DisplayHints,
    /// Optional legacy alias keys (e.g. `"rms"`, `"gst_dip_set"`) for backwards compatibility.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Optional mathematical formulation, interpretation guide, and geophysical citations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<AlgorithmDoc>,
}

fn default_version() -> u32 {
    1
}
fn default_safety() -> SafetyTier {
    SafetyTier::InterpretationEdit
}
fn default_job_class() -> JobClass {
    JobClass::ComputeHeavy
}

impl OperatorDescriptor {
    /// Resolve this operator's mathematical documentation & citations: uses explicit plugin/descriptor
    /// `doc` if supplied, otherwise falls back to SeisTect's built-in geophysical reference catalog.
    pub fn effective_doc(&self) -> Option<AlgorithmDoc> {
        self.doc
            .clone()
            .or_else(|| crate::docs::builtin_algorithm_doc(self.id.as_str()))
    }

    /// Generate a JSON Schema object describing `params` for MCP / AI tool discovery.
    pub fn params_json_schema(&self) -> Value {
        let mut props = Map::new();
        for p in &self.params {
            props.insert(p.key.clone(), p.to_json_schema());
        }
        json!({
            "type": "object",
            "properties": props,
            "additionalProperties": false
        })
    }

    /// True if this operator takes 1 `Volume3D` input, produces 1 `Volume3D` output,
    /// and supports minimal-halo interactive slice evaluation.
    pub fn is_live_slice_attribute(&self) -> bool {
        let vol_in = self
            .inputs
            .iter()
            .filter(|p| p.kind == PortKind::Volume3D && !p.optional)
            .count();
        let vol_out = self
            .outputs
            .iter()
            .filter(|p| p.kind == PortKind::Volume3D)
            .count();
        vol_in == 1 && vol_out == 1 && self.execution.supports_live_slice()
    }
}
