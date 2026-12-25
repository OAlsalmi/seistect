use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};

use crate::abi_v3::{LoadedPluginBundle, PluginGlobalOp};
use crate::error::OpError;
use crate::kernel::{DynBrickKernel, DynGridKernel2D};
use crate::schema::{BackendKind, OperatorCategory, OperatorDescriptor, OperatorId};

/// Opaque handle identifying a mounted native plugin in [`OperatorRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PluginId(pub u64);

/// Policy for choosing which backend implementation executes a requested operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendPolicy {
    /// Automatically pick the highest-priority registered backend (MojoGpu > wgpu > MojoCpu > RustCpu).
    #[default]
    AutoFastest,
    /// Prefer Mojo CPU/GPU when available, falling back to wgpu or Rust CPU.
    PreferMojo,
    /// Prefer GPU (`MojoGpu` / `WgpuCompute`) when available, falling back to CPU.
    PreferGpu,
    /// Require an explicit backend kind (returns `BackendUnavailable` if absent).
    Force(BackendKind),
}

impl BackendPolicy {
    fn score(self, kind: BackendKind) -> Option<u32> {
        match self {
            Self::AutoFastest => Some(kind.default_priority()),
            Self::PreferMojo => Some(match kind {
                BackendKind::MojoGpu => 500,
                BackendKind::MojoCpu => 450,
                BackendKind::WgpuCompute => 300,
                BackendKind::RustCpu => 100,
                BackendKind::Subprocess => 50,
            }),
            Self::PreferGpu => Some(match kind {
                BackendKind::MojoGpu => 500,
                BackendKind::WgpuCompute => 450,
                BackendKind::MojoCpu => 200,
                BackendKind::RustCpu => 100,
                BackendKind::Subprocess => 50,
            }),
            Self::Force(target) => (kind == target).then_some(1000),
        }
    }
}

/// Concrete backend implementation registered under an [`OperatorId`].
#[derive(Clone)]
pub enum BackendImpl {
    Brick(Arc<dyn DynBrickKernel>),
    Grid2D(Arc<dyn DynGridKernel2D>),
    GlobalPlugin(Arc<PluginGlobalOp>),
}

impl BackendImpl {
    pub fn backend_kind(&self) -> BackendKind {
        match self {
            Self::Brick(k) => k.backend_kind(),
            Self::Grid2D(k) => k.backend_kind(),
            Self::GlobalPlugin(g) => g.backend,
        }
    }

    pub fn backend_label(&self) -> &str {
        match self {
            Self::Brick(k) => k.backend_label(),
            Self::Grid2D(k) => k.backend_label(),
            Self::GlobalPlugin(g) => &g.label,
        }
    }

    pub fn descriptor(&self) -> &OperatorDescriptor {
        match self {
            Self::Brick(k) => k.descriptor(),
            Self::Grid2D(k) => k.descriptor(),
            Self::GlobalPlugin(g) => &g.descriptor,
        }
    }
}

struct BackendEntry {
    plugin_id: Option<PluginId>,
    priority_boost: u32,
    implementation: BackendImpl,
}

struct RegisteredSlot {
    descriptor: OperatorDescriptor,
    backends: Vec<BackendEntry>,
}

/// Read-only catalog entry returned to UI panels, Command Palette, and MCP `seistect_list_operators`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub descriptor: OperatorDescriptor,
    pub available_backends: Vec<BackendKind>,
    pub backend_labels: Vec<String>,
    pub is_plugin: bool,
}

struct RegistryInner {
    slots: HashMap<OperatorId, RegisteredSlot>,
    aliases: HashMap<String, OperatorId>,
    plugins: HashMap<PluginId, String>,
    named_plugins: HashMap<String, PluginId>,
}

/// Thread-safe universal catalog mapping every [`OperatorId`] to its contract (`OperatorDescriptor`)
/// and one or more backend implementations (`RustCpu`, `WgpuCompute`, `MojoCpu`, `MojoGpu`, `Subprocess`).
///
/// Supports multiple simultaneous native plugins and lock-safe hot-reloading without unloading
/// any `.so` that is currently executing on a worker thread.
pub struct OperatorRegistry {
    inner: RwLock<RegistryInner>,
    version: AtomicU64,
    next_plugin_id: AtomicU64,
}

impl Default for OperatorRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl OperatorRegistry {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(RegistryInner {
                slots: HashMap::new(),
                aliases: HashMap::new(),
                plugins: HashMap::new(),
                named_plugins: HashMap::new(),
            }),
            version: AtomicU64::new(1),
            next_plugin_id: AtomicU64::new(1),
        }
    }

    /// Monotonically increasing revision bumped on every registration or plugin hot-reload
    /// (lets UI widgets and slice caches invalidate automatically).
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    fn bump_version(&self) {
        self.version.fetch_add(1, Ordering::Release);
    }

    /// Register a pure-Rust / wgpu / built-in [`DynBrickKernel`].
    pub fn register_brick_kernel(&self, kernel: Arc<dyn DynBrickKernel>) {
        self.insert_impl(BackendImpl::Brick(kernel), None, 0);
    }

    /// Register a pure-Rust / built-in [`DynGridKernel2D`].
    pub fn register_grid_kernel(&self, kernel: Arc<dyn DynGridKernel2D>) {
        self.insert_impl(BackendImpl::Grid2D(kernel), None, 0);
    }

    /// Register a descriptor-only contract (for Tier-2 `Operator`s registered in `seis-runtime`
    /// that also want to appear in `OperatorRegistry` discovery & schema lookup).
    pub fn register_descriptor_only(&self, descriptor: OperatorDescriptor) {
        let mut guard = self.inner.write().expect("OperatorRegistry poisoned");
        let id = descriptor.id.clone();
        for alias in &descriptor.aliases {
            guard
                .aliases
                .insert(alias.to_ascii_lowercase(), id.clone());
        }
        guard
            .aliases
            .insert(id.0.to_ascii_lowercase(), id.clone());
        guard.slots.entry(id).or_insert_with(|| RegisteredSlot {
            descriptor,
            backends: Vec::new(),
        });
        drop(guard);
        self.bump_version();
    }

    /// Mount all kernels/operators exported by a loaded native plugin bundle (ABI v3 or v1/v2 shim)
    /// and return its [`PluginId`] for later unloading or hot-reloading.
    pub fn mount_plugin(&self, bundle: LoadedPluginBundle) -> PluginId {
        let pid = PluginId(self.next_plugin_id.fetch_add(1, Ordering::Relaxed));
        self.mount_plugin_with_id(pid, bundle);
        pid
    }

    /// Hot-reload an existing plugin slot in place (atomically removes old entries for `pid` and
    /// mounts the new bundle while any in-flight jobs keep their `Arc<LoadedPlugin>` alive).
    pub fn replace_plugin(&self, pid: PluginId, bundle: LoadedPluginBundle) {
        self.unmount_plugin(pid);
        self.mount_plugin_with_id(pid, bundle);
    }

    /// Mount or hot-replace a named custom plugin (e.g. an agent-authored Mojo kernel keyed by
    /// `"mojo.agent.my_filter"`) WITHOUT touching the core built-in Mojo plugin or other custom
    /// plugins. Multiple distinct agent plugins can remain mounted simultaneously for DAG fusion.
    pub fn mount_or_replace_named_plugin(
        &self,
        plugin_key: &str,
        bundle: LoadedPluginBundle,
    ) -> PluginId {
        let key = plugin_key.trim().to_ascii_lowercase();
        let existing = {
            let guard = self.inner.read().expect("OperatorRegistry poisoned");
            guard.named_plugins.get(&key).copied()
        };
        let pid = if let Some(pid) = existing {
            self.replace_plugin(pid, bundle);
            pid
        } else {
            self.mount_plugin(bundle)
        };
        let mut guard = self.inner.write().expect("OperatorRegistry poisoned");
        guard.named_plugins.insert(key, pid);
        pid
    }

    fn mount_plugin_with_id(&self, pid: PluginId, bundle: LoadedPluginBundle) {
        {
            let mut guard = self.inner.write().expect("OperatorRegistry poisoned");
            guard.plugins.insert(pid, bundle.plugin.label.clone());
        }
        for k in bundle.brick_kernels {
            self.insert_impl(BackendImpl::Brick(k), Some(pid), 0);
        }
        for g in bundle.grid_kernels {
            self.insert_impl(BackendImpl::Grid2D(g), Some(pid), 0);
        }
        for op in bundle.global_ops {
            self.insert_impl(BackendImpl::GlobalPlugin(op), Some(pid), 0);
        }
    }

    /// Unmount every backend contributed by `pid` (removes operator slots that have no remaining
    /// backends, while leaving built-in Rust/wgpu fallbacks intact!).
    pub fn unmount_plugin(&self, pid: PluginId) {
        let mut guard = self.inner.write().expect("OperatorRegistry poisoned");
        guard.plugins.remove(&pid);
        let mut empty_ids = Vec::new();
        for (id, slot) in &mut guard.slots {
            let had_plugin = slot.backends.iter().any(|b| b.plugin_id == Some(pid));
            if had_plugin {
                slot.backends.retain(|b| b.plugin_id != Some(pid));
                if slot.backends.is_empty() {
                    empty_ids.push(id.clone());
                }
            }
        }
        for id in &empty_ids {
            guard.slots.remove(id);
        }
        if !empty_ids.is_empty() {
            guard.aliases.retain(|_, target| !empty_ids.contains(target));
        }
        drop(guard);
        self.bump_version();
    }

    fn insert_impl(
        &self,
        implementation: BackendImpl,
        plugin_id: Option<PluginId>,
        priority_boost: u32,
    ) {
        let desc = implementation.descriptor().clone();
        let id = desc.id.clone();
        let kind = implementation.backend_kind();
        let mut guard = self.inner.write().expect("OperatorRegistry poisoned");
        for alias in &desc.aliases {
            guard
                .aliases
                .insert(alias.to_ascii_lowercase(), id.clone());
        }
        guard
            .aliases
            .insert(id.0.to_ascii_lowercase(), id.clone());

        let slot = guard.slots.entry(id).or_insert_with(|| RegisteredSlot {
            descriptor: desc,
            backends: Vec::new(),
        });
        // Replace an existing entry with identical (backend_kind, plugin_id) to stay idempotent.
        slot.backends
            .retain(|b| !(b.implementation.backend_kind() == kind && b.plugin_id == plugin_id));
        slot.backends.push(BackendEntry {
            plugin_id,
            priority_boost,
            implementation,
        });
        drop(guard);
        self.bump_version();
    }

    /// Resolve a canonical [`OperatorId`] from either an exact ID or a legacy alias (case-insensitive).
    pub fn resolve_id(&self, id_or_alias: &str) -> Option<OperatorId> {
        let key = id_or_alias.trim().to_ascii_lowercase();
        let guard = self.inner.read().expect("OperatorRegistry poisoned");
        guard.aliases.get(&key).cloned()
    }

    pub fn descriptor(&self, id_or_alias: &str) -> Option<OperatorDescriptor> {
        let guard = self.inner.read().expect("OperatorRegistry poisoned");
        let id = guard.aliases.get(&id_or_alias.trim().to_ascii_lowercase())?;
        guard.slots.get(id).map(|s| s.descriptor.clone())
    }

    /// Resolve the highest-priority [`BackendImpl`] matching `policy`.
    pub fn resolve_backend(
        &self,
        id_or_alias: &str,
        policy: BackendPolicy,
    ) -> Result<BackendImpl, OpError> {
        let guard = self.inner.read().expect("OperatorRegistry poisoned");
        let id = guard
            .aliases
            .get(&id_or_alias.trim().to_ascii_lowercase())
            .ok_or_else(|| OpError::NotFound(id_or_alias.to_string()))?;
        let slot = guard
            .slots
            .get(id)
            .ok_or_else(|| OpError::NotFound(id_or_alias.to_string()))?;

        slot.backends
            .iter()
            .filter_map(|entry| {
                let base = policy.score(entry.implementation.backend_kind())?;
                Some((base + entry.priority_boost, &entry.implementation))
            })
            .max_by_key(|(score, _)| *score)
            .map(|(_, imp)| imp.clone())
            .ok_or_else(|| OpError::BackendUnavailable {
                operator: id.0.clone(),
                reason: format!("No registered backend satisfies policy {policy:?}"),
            })
    }

    /// Convenience helper returning a [`DynBrickKernel`] for tiled 3D volume/slice execution.
    pub fn resolve_brick_kernel(
        &self,
        id_or_alias: &str,
        policy: BackendPolicy,
    ) -> Result<Arc<dyn DynBrickKernel>, OpError> {
        match self.resolve_backend(id_or_alias, policy)? {
            BackendImpl::Brick(k) => Ok(k),
            _ => Err(OpError::BackendUnavailable {
                operator: id_or_alias.to_string(),
                reason: "Operator is not a tiled BrickKernel".into(),
            }),
        }
    }

    /// Convenience helper returning a [`DynGridKernel2D`] for 2D horizon/surface execution.
    pub fn resolve_grid_kernel(
        &self,
        id_or_alias: &str,
        policy: BackendPolicy,
    ) -> Result<Arc<dyn DynGridKernel2D>, OpError> {
        match self.resolve_backend(id_or_alias, policy)? {
            BackendImpl::Grid2D(k) => Ok(k),
            _ => Err(OpError::BackendUnavailable {
                operator: id_or_alias.to_string(),
                reason: "Operator is not a 2D GridKernel2D".into(),
            }),
        }
    }

    /// Convenience helper returning a global native ABI v3 plugin operator (e.g. Mojo 3D Flattener).
    pub fn resolve_global_plugin(
        &self,
        id_or_alias: &str,
        policy: BackendPolicy,
    ) -> Result<Arc<PluginGlobalOp>, OpError> {
        match self.resolve_backend(id_or_alias, policy)? {
            BackendImpl::GlobalPlugin(g) => Ok(g),
            _ => Err(OpError::BackendUnavailable {
                operator: id_or_alias.to_string(),
                reason: "Operator is not a GlobalVolume native plugin".into(),
            }),
        }
    }

    /// Produce a deterministic sorted snapshot of all registered operators (optionally filtered
    /// by category or backend kind) for UI Command Palette, Inspector, and MCP discovery.
    pub fn catalog(
        &self,
        category: Option<OperatorCategory>,
        backend: Option<BackendKind>,
    ) -> Vec<CatalogEntry> {
        let guard = self.inner.read().expect("OperatorRegistry poisoned");
        let mut out: Vec<CatalogEntry> = guard
            .slots
            .values()
            .filter(|slot| category.is_none_or(|c| slot.descriptor.category == c))
            .filter(|slot| {
                backend.is_none_or(|bk| {
                    slot.backends
                        .iter()
                        .any(|b| b.implementation.backend_kind() == bk)
                })
            })
            .map(|slot| {
                let mut kinds: Vec<BackendKind> = slot
                    .backends
                    .iter()
                    .map(|b| b.implementation.backend_kind())
                    .collect();
                kinds.sort_by_key(|k| std::cmp::Reverse(k.default_priority()));
                kinds.dedup();
                let labels: Vec<String> = slot
                    .backends
                    .iter()
                    .map(|b| b.implementation.backend_label().to_string())
                    .collect();
                let is_plugin = !slot.backends.is_empty()
                    && slot.backends.iter().all(|b| b.plugin_id.is_some());
                CatalogEntry {
                    descriptor: slot.descriptor.clone(),
                    available_backends: kinds,
                    backend_labels: labels,
                    is_plugin,
                }
            })
            .collect();
        out.sort_by(|a, b| a.descriptor.id.cmp(&b.descriptor.id));
        out
    }

    pub fn loaded_plugins(&self) -> Vec<(PluginId, String)> {
        let guard = self.inner.read().expect("OperatorRegistry poisoned");
        let mut out: Vec<_> = guard
            .plugins
            .iter()
            .map(|(&id, lbl)| (id, lbl.clone()))
            .collect();
        out.sort_by_key(|(id, _)| id.0);
        out
    }
}
