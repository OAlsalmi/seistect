use std::ops::{Deref, DerefMut, Index, IndexMut};
use std::slice::SliceIndex;
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Copy-on-Write vector backed by `Arc<Vec<T>>`.
///
/// Designed for large seismic interpretation buffers (`Horizon3D::z_grid`, `Geobody3D::voxels`,
/// etc.) so Undo/Redo snapshots and background worker clones share identical data in **O(1)**
/// time and **0 extra bytes**, only cloning an individual buffer if and when it is mutated.
///
/// Serializes and deserializes identically to `Vec<T>` for full on-disk compatibility.
#[derive(Debug)]
pub struct CowVec<T>(Arc<Vec<T>>);

impl<T> CowVec<T> {
    #[inline]
    pub fn new() -> Self {
        Self(Arc::new(Vec::new()))
    }

    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self(Arc::new(Vec::with_capacity(capacity)))
    }

    #[inline]
    pub fn from_elem(value: T, len: usize) -> Self
    where
        T: Clone,
    {
        Self(Arc::new(vec![value; len]))
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.0.as_slice()
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T]
    where
        T: Clone,
    {
        Arc::make_mut(&mut self.0).as_mut_slice()
    }

    /// Obtain a mutable reference to the underlying `Vec<T>`, cloning the buffer
    /// only if another `CowVec` (e.g. an Undo snapshot) shares ownership.
    #[inline]
    pub fn make_mut(&mut self) -> &mut Vec<T>
    where
        T: Clone,
    {
        Arc::make_mut(&mut self.0)
    }

    #[inline]
    pub fn push(&mut self, value: T)
    where
        T: Clone,
    {
        Arc::make_mut(&mut self.0).push(value);
    }

    /// Clear all elements. If this buffer is shared, detaches to an empty `Vec`
    /// without cloning the shared allocation.
    #[inline]
    pub fn clear(&mut self) {
        if self.0.is_empty() {
            return;
        }
        if let Some(vec) = Arc::get_mut(&mut self.0) {
            vec.clear();
        } else {
            self.0 = Arc::new(Vec::new());
        }
    }

    #[inline]
    pub fn resize(&mut self, new_len: usize, value: T)
    where
        T: Clone,
    {
        if self.0.len() == new_len {
            return;
        }
        Arc::make_mut(&mut self.0).resize(new_len, value);
    }

    #[inline]
    pub fn truncate(&mut self, len: usize)
    where
        T: Clone,
    {
        if len >= self.0.len() {
            return;
        }
        if len == 0 {
            self.clear();
            return;
        }
        Arc::make_mut(&mut self.0).truncate(len);
    }

    #[inline]
    pub fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I)
    where
        T: Clone,
    {
        Arc::make_mut(&mut self.0).extend(iter);
    }

    #[inline]
    pub fn retain<F>(&mut self, f: F)
    where
        T: Clone,
        F: FnMut(&T) -> bool,
    {
        Arc::make_mut(&mut self.0).retain(f);
    }

    #[inline]
    pub fn into_vec(self) -> Vec<T>
    where
        T: Clone,
    {
        Arc::unwrap_or_clone(self.0)
    }

    /// Returns `true` if `self` and `other` share the exact same underlying heap buffer.
    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Current strong reference count of the shared buffer.
    #[inline]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }
}

impl<T> Clone for CowVec<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> Default for CowVec<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: PartialEq> PartialEq for CowVec<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || *self.0 == *other.0
    }
}

impl<T: Eq> Eq for CowVec<T> {}

impl<T> Deref for CowVec<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.0.as_slice()
    }
}

impl<T: Clone> DerefMut for CowVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::make_mut(&mut self.0).as_mut_slice()
    }
}

impl<T> AsRef<[T]> for CowVec<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.0.as_slice()
    }
}

impl<T: Clone> AsMut<[T]> for CowVec<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        Arc::make_mut(&mut self.0).as_mut_slice()
    }
}

impl<T, I: SliceIndex<[T]>> Index<I> for CowVec<T> {
    type Output = I::Output;

    #[inline]
    fn index(&self, index: I) -> &Self::Output {
        &self.0[index]
    }
}

impl<T: Clone, I: SliceIndex<[T]>> IndexMut<I> for CowVec<T> {
    #[inline]
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        &mut Arc::make_mut(&mut self.0)[index]
    }
}

impl<T> From<Vec<T>> for CowVec<T> {
    #[inline]
    fn from(v: Vec<T>) -> Self {
        Self(Arc::new(v))
    }
}

impl<T: Clone> From<&[T]> for CowVec<T> {
    #[inline]
    fn from(s: &[T]) -> Self {
        Self(Arc::new(s.to_vec()))
    }
}

impl<T> FromIterator<T> for CowVec<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self(Arc::new(iter.into_iter().collect()))
    }
}

impl<'a, T> IntoIterator for &'a CowVec<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a, T: Clone> IntoIterator for &'a mut CowVec<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        Arc::make_mut(&mut self.0).iter_mut()
    }
}

impl<T: Clone> IntoIterator for CowVec<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        Arc::unwrap_or_clone(self.0).into_iter()
    }
}

impl<T: Serialize> Serialize for CowVec<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_slice().serialize(serializer)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for CowVec<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<T>::deserialize(deserializer).map(Self::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clone_shares_heap_until_mutated() {
        let a = CowVec::from(vec![1.0_f32, 2.0, 3.0]);
        let mut b = a.clone();
        assert!(a.ptr_eq(&b));
        assert_eq!(a.strong_count(), 2);

        // Immutable read does not detach
        assert_eq!(b[1], 2.0);
        assert!(a.ptr_eq(&b));

        // Mutation triggers copy-on-write only on `b`
        b[1] = 99.0;
        assert!(!a.ptr_eq(&b));
        assert_eq!(a.as_slice(), &[1.0, 2.0, 3.0]);
        assert_eq!(b.as_slice(), &[1.0, 99.0, 3.0]);
    }

    #[test]
    fn clear_on_shared_buffer_detaches_without_mutating_original() {
        let a = CowVec::from(vec![10_u32, 20, 30]);
        let mut b = a.clone();
        b.clear();
        assert!(b.is_empty());
        assert_eq!(a.as_slice(), &[10, 20, 30]);
        assert_eq!(a.strong_count(), 1);
    }
}
