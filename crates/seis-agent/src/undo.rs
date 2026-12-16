use seis_interp::{
    FaultSurface, Geobody3D, GeologicalHypothesis, GeologicalStructure, GeologicalSynthesis,
    Horizon3D, PointSet3D, Polygon3D,
};

/// Lightweight snapshot of all mutable interpretation & structure state,
/// enabling unified one-click Undo/Redo across BOTH manual canvas edits and AI agent turns.
#[derive(Debug, Clone)]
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

/// Bounded undo/redo history unifying manual interpretation actions and autonomous agent turns.
#[derive(Debug, Default)]
pub struct WorkspaceUndoStack {
    undo: Vec<WorkspaceTransaction>,
    redo: Vec<WorkspaceTransaction>,
    max_entries: usize,
}

impl WorkspaceUndoStack {
    pub fn new(max_entries: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            max_entries: max_entries.max(4),
        }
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
}
