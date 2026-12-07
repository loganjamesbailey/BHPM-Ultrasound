// Copyright (c) 2019 Steven Atkinson
//
// Licensed under the MIT License. See LICENSE at the repository root.

//! Squared distance, the RBF kernel, and small numeric helpers from
//! `bhpm.jax_code.models.kernels` and `bhpm.jax_code.util`.

use crate::linalg::LinAlgError;
use crate::matrix::Dense;

/// RBF hyperparameters after the positive `exp` transform.
///
/// `scales` are per-input length scales. The kernel is
/// `variance * exp(-||(x - y) / scales||^2)`, matching `kernels.rbf` (the
/// conventional one-half is absorbed into the length scale).
#[derive(Clone, Debug, PartialEq)]
pub struct RbfParams {
    pub variance: f64,
    pub scales: Vec<f64>,
}

/// Pairwise squared Euclidean distance.
///
/// Distances are sums of squared coordinate differences. The Python
/// implementation expands `||z1||^2 - 2 z1·z2 + ||z2||^2`, which can go
/// slightly negative; `clip_up` on that result is commented out in
/// `kernels.py`. This form stays non-negative for finite inputs.
pub fn squared_distance(
    x1: &Dense,
    x2: &Dense,
    scales: Option<&[f64]>,
) -> Result<Dense, LinAlgError> {
    if x1.ncols() != x2.ncols() {
        return Err(LinAlgError::ShapeMismatch);
    }
    let width = x1.ncols();
    if let Some(scales) = scales {
        if scales.len() != width {
            return Err(LinAlgError::ShapeMismatch);
        }
    }
    let n = x1.nrows();
    let m = x2.nrows();
    let mut data = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            let mut acc = 0.0;
            for k in 0..width {
                let scale = scales.map(|s| s[k]).unwrap_or(1.0);
                let dz = x1.get(i, k) / scale - x2.get(j, k) / scale;
                acc += dz * dz;
            }
            data[i * m + j] = acc;
        }
    }
    Dense::new(n, m, data)
}

/// Full RBF Gram matrix, shape `(x1.nrows(), x2.nrows())`.
pub fn rbf_apply(params: &RbfParams, x1: &Dense, x2: &Dense) -> Result<Dense, LinAlgError> {
    let distance = squared_distance(x1, x2, Some(&params.scales))?;
    let data = distance
        .data()
        .iter()
        .map(|d| params.variance * (-d).exp())
        .collect();
    Dense::new(distance.nrows(), distance.ncols(), data)
}

/// Diagonal of an RBF Gram matrix. Every entry is `variance`.
pub fn rbf_diag(params: &RbfParams, x: &Dense) -> Vec<f64> {
    vec![params.variance; x.nrows()]
}

/// RBF kernel of one pair of vectors.
pub fn rbf_single(params: &RbfParams, x1: &[f64], x2: &[f64]) -> Result<f64, LinAlgError> {
    if x1.len() != x2.len() || params.scales.len() != x1.len() {
        return Err(LinAlgError::ShapeMismatch);
    }
    let mut r2 = 0.0;
    for k in 0..x1.len() {
        let dr = (x1[k] - x2[k]) / params.scales[k];
        r2 += dr * dr;
    }
    Ok(params.variance * (-r2).exp())
}

/// Root mean squared error.
///
/// Returns [`LinAlgError::ShapeMismatch`] when the lengths differ and
/// [`LinAlgError::Empty`] when both slices are empty. NumPy's mean of an
/// empty slice is NaN; this function refuses that input instead.
pub fn rmse(x: &[f64], y: &[f64]) -> Result<f64, LinAlgError> {
    if x.len() != y.len() {
        return Err(LinAlgError::ShapeMismatch);
    }
    if x.is_empty() {
        return Err(LinAlgError::Empty);
    }
    let mean = x
        .iter()
        .zip(y.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / (x.len() as f64);
    Ok(mean.sqrt())
}

/// Replace negative finite values with zero. NaN stays NaN.
///
/// This is the primal of `util.clip_up`. The custom JAX JVP, which passes
/// the derivative through unchanged, has no counterpart here.
pub fn clip_up(x: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|v| if v.is_nan() { f64::NAN } else { v.max(0.0) })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len());
        for (g, e) in got.iter().zip(expected) {
            assert!((g - e).abs() <= tol, "got {g} expected {e} (tol {tol})");
        }
    }

    fn unit_rbf() -> RbfParams {
        RbfParams {
            variance: 1.0,
            scales: vec![1.0],
        }
    }

    #[test]
    fn squared_distance_matches_definition() {
        let x1 = Dense::from_rows(&[&[0.0, 0.0], &[1.0, 0.0]]).unwrap();
        let x2 = Dense::from_rows(&[&[1.0, 0.0]]).unwrap();
        let got = squared_distance(&x1, &x2, Some(&[2.0, 1.0])).unwrap();
        // (0-1)/2 = -0.5, (0-0)/1 = 0 -> 0.25
        // (1-1)/2 = 0, (0-0)/1 = 0 -> 0
        assert_close(got.data(), &[0.25, 0.0], 1e-12);
    }

    #[test]
    fn rbf_known_pair_and_symmetry() {
        let params = RbfParams {
            variance: 2.0,
            scales: vec![1.0, 1.0],
        };
        let x = Dense::from_rows(&[&[0.0, 0.0], &[1.0, 0.0]]).unwrap();
        let gram = rbf_apply(&params, &x, &x).unwrap();
        let expected_off = 2.0 * (-1.0_f64).exp();
        assert_close(gram.data(), &[2.0, expected_off, expected_off, 2.0], 1e-12);
        assert_close(&rbf_diag(&params, &x), &[2.0, 2.0], 0.0);
        let single = rbf_single(&params, &[0.0, 0.0], &[1.0, 0.0]).unwrap();
        assert!((single - expected_off).abs() < 1e-12);
        assert!((gram.get(0, 1) - single).abs() < 1e-12);
    }

    #[test]
    fn rbf_diag_ignores_coordinates() {
        let params = unit_rbf();
        let x = Dense::from_rows(&[&[10.0], &[-4.0], &[0.5]]).unwrap();
        assert_eq!(rbf_diag(&params, &x), vec![1.0, 1.0, 1.0]);
    }

    #[test]
    fn rbf_single_unit_inputs() {
        let params = unit_rbf();
        let got = rbf_single(&params, &[0.0], &[1.0]).unwrap();
        assert!((got - (-1.0_f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn rmse_known_value() {
        let got = rmse(&[1.0, 2.0, 3.0], &[1.0, 2.0, 5.0]).unwrap();
        assert!((got - (4.0_f64 / 3.0).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn rmse_rejects_empty_and_mismatch() {
        assert_eq!(rmse(&[], &[]), Err(LinAlgError::Empty));
        assert_eq!(rmse(&[1.0], &[1.0, 2.0]), Err(LinAlgError::ShapeMismatch));
    }

    #[test]
    fn clip_up_keeps_nan() {
        let got = clip_up(&[-1.5, 0.0, 2.0, f64::NAN]);
        assert_eq!(got[0], 0.0);
        assert_eq!(got[1], 0.0);
        assert_eq!(got[2], 2.0);
        assert!(got[3].is_nan());
    }
}
