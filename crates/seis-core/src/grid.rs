use serde::{Deserialize, Serialize};

/// Owned 2D floating-point grid in row-major `[il][xl]` order (`NaN` = unpicked / missing).
///
/// Shared across horizon interpretation, 2D surface kernels, Mojo Plugin ABI v3 (`Grid2D`),
/// and live viewport previews.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Grid2D {
    pub n_il: usize,
    pub n_xl: usize,
    pub values: Vec<f32>,
}

impl Grid2D {
    pub fn filled(n_il: usize, n_xl: usize, fill: f32) -> Self {
        Self {
            n_il,
            n_xl,
            values: vec![fill; n_il.saturating_mul(n_xl)],
        }
    }

    pub fn empty_nan(n_il: usize, n_xl: usize) -> Self {
        Self::filled(n_il, n_xl, f32::NAN)
    }

    pub fn from_vec(n_il: usize, n_xl: usize, values: Vec<f32>) -> Self {
        assert_eq!(
            values.len(),
            n_il.saturating_mul(n_xl),
            "Grid2D length mismatch"
        );
        Self { n_il, n_xl, values }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    pub fn index(&self, il: usize, xl: usize) -> usize {
        il * self.n_xl + xl
    }

    #[inline]
    pub fn get(&self, il: usize, xl: usize) -> f32 {
        self.values[il * self.n_xl + xl]
    }

    #[inline]
    pub fn set(&mut self, il: usize, xl: usize, v: f32) {
        self.values[il * self.n_xl + xl] = v;
    }

    pub fn valid_count(&self) -> usize {
        self.values.iter().filter(|v| v.is_finite()).count()
    }

    pub fn as_view(&self) -> Grid2DView<'_> {
        Grid2DView {
            n_il: self.n_il,
            n_xl: self.n_xl,
            data: &self.values,
        }
    }

    pub fn as_view_mut(&mut self) -> Grid2DViewMut<'_> {
        Grid2DViewMut {
            n_il: self.n_il,
            n_xl: self.n_xl,
            data: &mut self.values,
        }
    }
}

/// Borrowed zero-copy read view over a 2D `[il][xl]` float32 grid (`NaN` = unpicked).
#[derive(Debug, Clone, Copy)]
pub struct Grid2DView<'a> {
    pub n_il: usize,
    pub n_xl: usize,
    pub data: &'a [f32],
}

impl<'a> Grid2DView<'a> {
    pub fn new(n_il: usize, n_xl: usize, data: &'a [f32]) -> Self {
        assert_eq!(data.len(), n_il.saturating_mul(n_xl));
        Self { n_il, n_xl, data }
    }

    #[inline]
    pub fn get(&self, il: usize, xl: usize) -> f32 {
        self.data[il * self.n_xl + xl]
    }

    pub fn to_owned_grid(&self) -> Grid2D {
        Grid2D::from_vec(self.n_il, self.n_xl, self.data.to_vec())
    }
}

/// Borrowed zero-copy mutable view over a 2D `[il][xl]` float32 grid.
#[derive(Debug)]
pub struct Grid2DViewMut<'a> {
    pub n_il: usize,
    pub n_xl: usize,
    pub data: &'a mut [f32],
}

impl<'a> Grid2DViewMut<'a> {
    pub fn new(n_il: usize, n_xl: usize, data: &'a mut [f32]) -> Self {
        assert_eq!(data.len(), n_il.saturating_mul(n_xl));
        Self { n_il, n_xl, data }
    }

    #[inline]
    pub fn get(&self, il: usize, xl: usize) -> f32 {
        self.data[il * self.n_xl + xl]
    }

    #[inline]
    pub fn set(&mut self, il: usize, xl: usize, v: f32) {
        self.data[il * self.n_xl + xl] = v;
    }
}

/// Borrowed read-only 2D fault-wall barrier bitmap (`0 = open`, non-zero = blocked wall).
#[derive(Debug, Clone, Copy)]
pub struct FaultMask2DView<'a> {
    pub n_il: usize,
    pub n_xl: usize,
    pub blocked: &'a [u8],
}

impl<'a> FaultMask2DView<'a> {
    pub fn new(n_il: usize, n_xl: usize, blocked: &'a [u8]) -> Self {
        assert_eq!(blocked.len(), n_il.saturating_mul(n_xl));
        Self {
            n_il,
            n_xl,
            blocked,
        }
    }

    #[inline]
    pub fn is_blocked(&self, il: usize, xl: usize) -> bool {
        self.blocked[il * self.n_xl + xl] != 0
    }
}
