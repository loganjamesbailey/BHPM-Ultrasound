// Copyright (c) 2019 Steven Atkinson
//
// Licensed under the MIT License. See LICENSE at the repository root.

//! Row-major dense matrices.

use crate::linalg::LinAlgError;

/// Owned row-major matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Dense {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl Dense {
    /// Builds a matrix from row-major data.
    ///
    /// Returns [`LinAlgError::ShapeMismatch`] when `data.len()` is not
    /// `nrows * ncols`.
    pub fn new(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self, LinAlgError> {
        match nrows.checked_mul(ncols) {
            Some(len) if len == data.len() => Ok(Self { nrows, ncols, data }),
            _ => Err(LinAlgError::ShapeMismatch),
        }
    }

    /// Identity matrix of order `n`.
    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self {
            nrows: n,
            ncols: n,
            data,
        }
    }

    /// Matrix filled with `value`.
    pub fn filled(nrows: usize, ncols: usize, value: f64) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![value; nrows * ncols],
        }
    }

    /// Builds a matrix from row slices of equal length.
    pub fn from_rows(rows: &[&[f64]]) -> Result<Self, LinAlgError> {
        let nrows = rows.len();
        let ncols = rows.first().map(|r| r.len()).unwrap_or(0);
        if rows.iter().any(|r| r.len() != ncols) {
            return Err(LinAlgError::ShapeMismatch);
        }
        let mut data = Vec::with_capacity(nrows * ncols);
        for row in rows {
            data.extend_from_slice(row);
        }
        Self::new(nrows, ncols, data)
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Entry at row `i`, column `j`. Panics if the index is out of bounds.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.ncols + j]
    }

    /// Writes the entry at row `i`, column `j`. Panics if the index is out of bounds.
    pub fn set(&mut self, i: usize, j: usize, value: f64) {
        self.data[i * self.ncols + j] = value;
    }
}
