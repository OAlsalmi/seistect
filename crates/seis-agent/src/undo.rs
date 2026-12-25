use seis_interp::{
    FaultSurface, Geobody3D, GeologicalHypothesis, GeologicalStructure, GeologicalSynthesis,
    Horizon3D, PointSet3D, Polygon3D,
};
use serde::{Deserialize, Serialize};

/// Default maximum number of Undo/Redo checkpoints retained in memory.
/// Combined with Copy-on-Write (`CowVec`) sharing inside `Horizon3D` and `Geobody3D`,
/// this bounds worst-case Undo memory tightly even on multi-million-trace surveys.
pub const DEFAULT_MAX_UNDO_STEPS: usize = 5;

/// Copy-on-Write snapshot of all mutable interpretation & structure state,
/// enabling unified one-click Undo/Redo across BOTH manual canvas edits and AI agent turns.
///
/// Heavy arrays (`Horizon3D::z_grid`, `draped_attr`, `confidence_grid`, `provenance_grid`,
/// `termination_grid`, `termination_ref_ids`, and `Geobody3D::voxels`) are `CowVec`-backed,
/// so cloning a snapshot shares all unchanged buffers in O(1) with zero extra heap allocation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceSnapshot {
    pub horizons: Vec<Horizon3D>,
    pub faults: Vec<FaultSurface>,
    pub point_sets: Vec<PointSet3D>,
    pub polygons: Vec<Polygon3D>,
    pub geobodies: Vec<Geobody3D>,
    pub hypotheses: Vec<GeologicalHypothesis>,
    pub structures: Vec<GeologicalStructure>,
    pub synthesis: GeologicalSynthesis,
}

/// Recorded reversible transaction (either a manual edit or an agent tool/turn mutation).
#[derive(Debug, Clone)]
pub struct WorkspaceTransaction {
    pub label: String,
    /// Optional agent chat turn identifier so an entire multi-tool agent turn can be reverted in 1 click.
    pub turn_id: Option<u64>,
    pub before: WorkspaceSnapshot,
}

/// Bounded Copy-on-Write undo/redo history unifying manual interpretation actions
/// and autonomous agent turns (default: [`DEFAULT_MAX_UNDO_STEPS`] = 5 steps).
#[derive(Debug)]
pub struct WorkspaceUndoStack {
    undo: Vec<WorkspaceTransaction>,
    redo: Vec<WorkspaceTransaction>,
    max_entries: usize,
}

impl Default for WorkspaceUndoStack {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_UNDO_STEPS)
    }
}

impl WorkspaceUndoStack {
    pub fn new(max_entries: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            max_entries: max_entries.max(1),
        }
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn push(&mut self, label: impl Into<String>, turn_id: Option<u64>, before: WorkspaceSnapshot) {
        self.redo.clear();
        self.undo.push(WorkspaceTransaction {
            label: label.into(),
            turn_id,
            before,
        });
        if self.undo.len() > self.max_entries {
            self.undo.remove(0);
        }
    }

    /// Push only if the most recent entry does not already share the same `turn_id`
    /// (coalesces multiple agent tool calls inside one turn into a single turn-level checkpoint).
    pub fn push_turn_once(
        &mut self,
        label: impl Into<String>,
        turn_id: u64,
        before: WorkspaceSnapshot,
    ) {
        if self
            .undo
            .last()
            .is_some_and(|tx| tx.turn_id == Some(turn_id))
        {
            return;
        }
        self.push(label, Some(turn_id), before);
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo.len()
    }

    pub fn last_undo_label(&self) -> Option<&str> {
        self.undo.last().map(|t| t.label.as_str())
    }

    pub fn has_turn(&self, turn_id: u64) -> bool {
        self.undo.iter().any(|t| t.turn_id == Some(turn_id))
    }

    /// Undo the most recent transaction, returning `(label, restored_snapshot)`.
    pub fn undo(&mut self, current: WorkspaceSnapshot) -> Option<(String, WorkspaceSnapshot)> {
        let tx = self.undo.pop()?;
        let label = tx.label.clone();
        let restored = tx.before;
        self.redo.push(WorkspaceTransaction {
            label: tx.label,
            turn_id: tx.turn_id,
            before: current,
        });
        if self.redo.len() > self.max_entries {
            self.redo.remove(0);
        }
        Some((label, restored))
    }

    /// Undo back to the checkpoint recorded at the start of `turn_id` (inclusive).
    pub fn undo_turn(
        &mut self,
        turn_id: u64,
        mut current: WorkspaceSnapshot,
    ) -> Option<(String, WorkspaceSnapshot)> {
        if !self.has_turn(turn_id) {
            return None;
        }
        let mut last_label = String::new();
        while let Some(tx) = self.undo.pop() {
            let hit = tx.turn_id == Some(turn_id);
            last_label = tx.label.clone();
            let restored = tx.before;
            self.redo.push(WorkspaceTransaction {
                label: tx.label,
                turn_id: tx.turn_id,
                before: current,
            });
            if self.redo.len() > self.max_entries {
                self.redo.remove(0);
            }
            current = restored;
            if hit {
                break;
            }
        }
        Some((last_label, current))
    }

    /// Redo the most recently undone transaction, returning `(label, restored_snapshot)`.
    pub fn redo(&mut self, current: WorkspaceSnapshot) -> Option<(String, WorkspaceSnapshot)> {
        let tx = self.redo.pop()?;
        let label = tx.label.clone();
        let restored = tx.before;
        self.undo.push(WorkspaceTransaction {
            label: tx.label,
            turn_id: tx.turn_id,
            before: current,
        });
        if self.undo.len() > self.max_entries {
            self.undo.remove(0);
        }
        Some((label, restored))
    }

    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_interp::GeologicalStructure;

    fn snap(names: &[&str]) -> WorkspaceSnapshot {
        WorkspaceSnapshot {
            horizons: Vec::new(),
            faults: Vec::new(),
            point_sets: Vec::new(),
            polygons: Vec::new(),
            geobodies: Vec::new(),
            hypotheses: Vec::new(),
            structures: names
                .iter()
                .enumerate()
                .map(|(i, n)| GeologicalStructure::new(i + 1, *n, "Gas Show", [1, 1, 1]))
                .collect(),
            synthesis: GeologicalSynthesis::default(),
        }
    }

    #[test]
    fn undo_stack_reverts_and_redoes_turn_checkpoints() {
        let mut stack = WorkspaceUndoStack::new(16);
        stack.push_turn_once("Agent turn 1", 10, snap(&["Init"]));
        // Second call in same turn coalesces
        stack.push_turn_once("Agent turn 1 step 2", 10, snap(&["Init", "Mid"]));
        assert_eq!(stack.undo_len(), 1);

        stack.push("Manual polygon", None, snap(&["Init", "Mid", "Salt"]));
        assert_eq!(stack.undo_len(), 2);

        let cur = snap(&["Init", "Mid", "Salt", "Poly"]);
        let (lbl, restored) = stack.undo_turn(10, cur).unwrap();
        assert_eq!(lbl, "Agent turn 1");
        assert_eq!(restored.structures.len(), 1);
        assert_eq!(stack.redo_len(), 2);

        let (_, redone) = stack.redo(restored).unwrap();
        assert_eq!(redone.structures.len(), 3);
    }

    #[test]
    fn undo_stack_caps_history_at_five_steps() {
        let mut stack = WorkspaceUndoStack::default();
        assert_eq!(stack.max_entries(), 5);
        for i in 1..=8 {
            stack.push(format!("Step {i}"), None, snap(&["S"]));
        }
        assert_eq!(stack.undo_len(), 5);
        assert_eq!(stack.last_undo_label(), Some("Step 8"));

        let mut popped = Vec::new();
        let mut cur = snap(&["Final"]);
        while let Some((lbl, restored)) = stack.undo(cur) {
            popped.push(lbl);
            cur = restored;
        }
        assert_eq!(popped, vec!["Step 8", "Step 7", "Step 6", "Step 5", "Step 4"]);
        assert!(!stack.can_undo());
        assert_eq!(stack.redo_len(), 5);
    }

    #[test]
    fn cow_undo_shares_unchanged_horizon_and_geobody_buffers() {
        let mut h0 = Horizon3D::new("TopReservoir", 16, 16, [1.0, 0.7, 0.2, 1.0]);
        h0.ensure_metadata_grids();
        h0.draped_attr = vec![0.5_f32; 256].into();
        h0.set(4, 4, 25.0);

        let mut h1 = Horizon3D::new("BaseReservoir", 16, 16, [0.2, 0.8, 0.9, 1.0]);
        h1.ensure_metadata_grids();
        h1.draped_attr = vec![-0.25_f32; 256].into();
        h1.set(4, 4, 60.0);

        let gb = Geobody3D {
            id: 1,
            name: "ChannelBody".into(),
            color: [0.3, 0.9, 0.5, 1.0],
            visible: true,
            voxels: vec![[1, 2, 3], [1, 2, 4], [1, 3, 4]].into(),
            bbox_min: [1, 2, 3],
            bbox_max: [1, 3, 4],
            centroid_grid: [1.0, 2.3, 3.7],
            peak_value: 3.0,
            mean_value: 2.0,
            snr: 5.0,
            gross_rock_volume_m3: 100.0,
            provenance: "test".into(),
        };

        let mut live = WorkspaceSnapshot {
            horizons: vec![h0, h1],
            faults: Vec::new(),
            point_sets: Vec::new(),
            polygons: Vec::new(),
            geobodies: vec![gb],
            hypotheses: Vec::new(),
            structures: Vec::new(),
            synthesis: GeologicalSynthesis::default(),
        };

        // Push CoW checkpoint — zero buffer allocations!
        let mut stack = WorkspaceUndoStack::default();
        let checkpoint = live.clone();
        assert!(live.horizons[0].z_grid.ptr_eq(&checkpoint.horizons[0].z_grid));
        assert!(live.horizons[1].z_grid.ptr_eq(&checkpoint.horizons[1].z_grid));
        assert!(live.geobodies[0].voxels.ptr_eq(&checkpoint.geobodies[0].voxels));
        stack.push("Edit TopReservoir", None, checkpoint.clone());

        // Mutate ONLY horizon 0's z_grid
        live.horizons[0].set(4, 4, 99.0);
        // Changing horizon 1's visibility/color does NOT copy its z_grid either
        live.horizons[1].visible = false;

        // Horizon 0's z_grid detached on write, while its metadata grids, Horizon 1, and Geobody stay shared!
        assert!(!live.horizons[0].z_grid.ptr_eq(&checkpoint.horizons[0].z_grid));
        assert!(live.horizons[0].confidence_grid.ptr_eq(&checkpoint.horizons[0].confidence_grid));
        assert!(live.horizons[0].draped_attr.ptr_eq(&checkpoint.horizons[0].draped_attr));
        assert!(live.horizons[1].z_grid.ptr_eq(&checkpoint.horizons[1].z_grid));
        assert!(live.geobodies[0].voxels.ptr_eq(&checkpoint.geobodies[0].voxels));

        // Undo restores the exact original buffer and value
        let (_, restored) = stack.undo(live).unwrap();
        assert_eq!(restored.horizons[0].get(4, 4), Some(25.0));
        assert!(restored.horizons[0].z_grid.ptr_eq(&checkpoint.horizons[0].z_grid));
        assert!(restored.horizons[1].visible);
    }
}
