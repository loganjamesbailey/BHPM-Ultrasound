// Copyright (c) 2019 Steven Atkinson
//
// Licensed under the MIT License. See LICENSE at the repository root.

//! Cholesky factorization, jittered retries, and triangular solves.
//!
//! These follow `bhpm/jax_code/functions.py`. Two Python defects are not
//! reproduced: `jitchol` retries after a failed factorization (LAPACK raises
//! `LinAlgError`, which the Python `except RuntimeError` missed), and
//! `jitchol2` returns the factor on success rather than the original matrix.

use crate::matrix::Dense;

/// Default relative jitter used by [`jitchol2`], matching `functions.jitchol2`.
pub const JITTER2_DEFAULT: f64 = 1.0e-6;

/// Failure of a factorization or triangular solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinAlgError {
    /// The matrix was not square.
    NotSquare,
    /// Operand dimensions do not match.
    ShapeMismatch,
    /// A pivot was non-positive, or a value was not finite.
    NonPositiveDefinite,
    /// A triangular diagonal entry was zero or not finite.
    Singular,
    /// Every jitter attempt in [`jitchol`] failed.
    Failed,
    /// An operation was asked to reduce an empty slice.
    Empty,
}

impl std::fmt::Display for LinAlgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LinAlgError::NotSquare => write!(f, "matrix must be square"),
            LinAlgError::ShapeMismatch => write!(f, "incompatible shapes"),
            LinAlgError::NonPositiveDefinite => write!(f, "matrix is not positive definite"),
            LinAlgError::Singular => write!(f, "triangular factor is singular"),
            LinAlgError::Failed => write!(f, "Cholesky failed"),
            LinAlgError::Empty => write!(f, "input is empty"),
        }
    }
}

impl std::error::Error for LinAlgError {}

/// Lower Cholesky factor `L` such that `L L^T = a`.
///
/// The upper triangle of the result is zero, matching
/// `jax.scipy.linalg.cholesky(..., lower=True)`.
pub fn cholesky(a: &Dense) -> Result<Dense, LinAlgError> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LinAlgError::NotSquare);
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l[i * n + k] * l[j * n + k];
            }
            if i == j {
                let diag = a.get(i, i) - sum;
                // NaN is not greater than zero, so a non-finite pivot fails too.
                if diag.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                    return Err(LinAlgError::NonPositiveDefinite);
                }
                l[i * n + i] = diag.sqrt();
            } else {
                let pivot = l[j * n + j];
                let value = (a.get(i, j) - sum) / pivot;
                if !value.is_finite() {
                    return Err(LinAlgError::NonPositiveDefinite);
                }
                l[i * n + j] = value;
            }
        }
    }
    Dense::new(n, n, l)
}

/// Cholesky that adds increasing diagonal jitter after a failed factorization.
///
/// The schedule matches `functions.jitchol`: let `j` be the mean of the
/// diagonal, then try `j * 0.1^(10-i)` for `i = 0..9` (from `1e-10 * j`
/// through `0.1 * j`).
pub fn jitchol(a: &Dense) -> Result<Dense, LinAlgError> {
    if a.nrows() != a.ncols() {
        return Err(LinAlgError::NotSquare);
    }
    if let Ok(factor) = cholesky(a) {
        return Ok(factor);
    }
    let n = a.nrows();
    let j = mean_diag(a)?;
    for i in 0..10 {
        let eps = j * 0.1_f64.powi(10 - i);
        let mut jittered = a.clone();
        for d in 0..n {
            jittered.set(d, d, a.get(d, d) + eps);
        }
        if let Ok(factor) = cholesky(&jittered) {
            return Ok(factor);
        }
    }
    Err(LinAlgError::Failed)
}

/// One-shot jittered Cholesky.
///
/// `jitter` is scaled by the mean diagonal, matching `_jitchol2_2d`. On
/// success the factor is returned. Python's `lax.cond` false branch returned
/// the original matrix instead; this function does not.
pub fn jitchol2(x: &Dense, jitter: f64) -> Result<Dense, LinAlgError> {
    if x.nrows() != x.ncols() {
        return Err(LinAlgError::NotSquare);
    }
    if let Ok(factor) = cholesky(x) {
        return Ok(factor);
    }
    let scaled = jitter * mean_diag(x)?;
    let jittered = add_diag(x, scaled);
    cholesky(&jittered)
}

/// Batched one-shot jittered Cholesky, matching `_jitchol2_3d`.
///
/// Each matrix gets its own jitter `1e-12 + jitter * mean(diag)`.
pub fn jitchol2_batch(matrices: &[Dense], jitter: f64) -> Result<Vec<Dense>, LinAlgError> {
    let mut out = Vec::with_capacity(matrices.len());
    for x in matrices {
        if x.nrows() != x.ncols() {
            return Err(LinAlgError::NotSquare);
        }
        if let Ok(factor) = cholesky(x) {
            out.push(factor);
            continue;
        }
        let scaled = 1.0e-12 + jitter * mean_diag(x)?;
        out.push(cholesky(&add_diag(x, scaled))?);
    }
    Ok(out)
}

/// `2 * sum(log(diag(factor)))`, the log-determinant of `factor * factor^T`.
///
/// Matches `functions.logdetchol`. A non-positive diagonal produces a NaN or
/// an infinity, as `ln` does, rather than an error.
pub fn logdetchol(factor: &Dense) -> Result<f64, LinAlgError> {
    let n = factor.nrows();
    if factor.ncols() != n {
        return Err(LinAlgError::NotSquare);
    }
    let mut sum = 0.0;
    for i in 0..n {
        sum += factor.get(i, i).ln();
    }
    Ok(2.0 * sum)
}

/// Solves `a X = b` for a triangular `a`.
///
/// `lower` selects forward substitution (`true`) or back substitution
/// (`false`), matching `functions.trtrs`.
pub fn trtrs(a: &Dense, b: &Dense, lower: bool) -> Result<Dense, LinAlgError> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LinAlgError::NotSquare);
    }
    if b.nrows() != n {
        return Err(LinAlgError::ShapeMismatch);
    }
    let k = b.ncols();
    let mut x = vec![0.0; n * k];
    if lower {
        for col in 0..k {
            for i in 0..n {
                let mut acc = b.get(i, col);
                for j in 0..i {
                    acc -= a.get(i, j) * x[j * k + col];
                }
                let pivot = a.get(i, i);
                if pivot == 0.0 || !pivot.is_finite() {
                    return Err(LinAlgError::Singular);
                }
                let value = acc / pivot;
                if !value.is_finite() {
                    return Err(LinAlgError::Singular);
                }
                x[i * k + col] = value;
            }
        }
    } else {
        for col in 0..k {
            for i in (0..n).rev() {
                let mut acc = b.get(i, col);
                for j in (i + 1)..n {
                    acc -= a.get(i, j) * x[j * k + col];
                }
                let pivot = a.get(i, i);
                if pivot == 0.0 || !pivot.is_finite() {
                    return Err(LinAlgError::Singular);
                }
                let value = acc / pivot;
                if !value.is_finite() {
                    return Err(LinAlgError::Singular);
                }
                x[i * k + col] = value;
            }
        }
    }
    Dense::new(n, k, x)
}

/// Solves `a X = b` for each right-hand side, reusing one factor.
///
/// Matches the `a.ndim == 2 and b.ndim == 3` branch of `functions.trtrs`,
/// which tiles `a` across the batch.
pub fn trtrs_tile(a: &Dense, batch: &[Dense], lower: bool) -> Result<Vec<Dense>, LinAlgError> {
    let mut out = Vec::with_capacity(batch.len());
    for b in batch {
        out.push(trtrs(a, b, lower)?);
    }
    Ok(out)
}

fn mean_diag(a: &Dense) -> Result<f64, LinAlgError> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LinAlgError::NotSquare);
    }
    if n == 0 {
        return Err(LinAlgError::Empty);
    }
    let mut sum = 0.0;
    for i in 0..n {
        sum += a.get(i, i);
    }
    Ok(sum / n as f64)
}

fn add_diag(a: &Dense, eps: f64) -> Dense {
    let mut jittered = a.clone();
    for d in 0..a.nrows() {
        jittered.set(d, d, a.get(d, d) + eps);
    }
    jittered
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

    fn spd_2x2() -> Dense {
        Dense::from_rows(&[&[4.0, 2.0], &[2.0, 3.0]]).unwrap()
    }

    #[test]
    fn test_logdetchol_identity() {
        let eye = Dense::eye(3);
        let val = logdetchol(&eye).unwrap();
        assert_eq!(val, 0.0);
    }

    #[test]
    fn test_cholesky_identity() {
        let eye = Dense::eye(3);
        let factor = cholesky(&eye).unwrap();
        assert_close(factor.data(), eye.data(), 0.0);
    }

    #[test]
    fn test_trtrs_identity_shape_and_values() {
        let eye = Dense::eye(3);
        let b = Dense::filled(3, 2, 1.0);
        let x = trtrs(&eye, &b, true).unwrap();
        assert_eq!(x.nrows(), b.nrows());
        assert_eq!(x.ncols(), b.ncols());
        assert_close(x.data(), b.data(), 0.0);
    }

    #[test]
    fn cholesky_known_factor_reconstructs() {
        let a = spd_2x2();
        let factor = cholesky(&a).unwrap();
        assert!((factor.get(0, 0) - 2.0).abs() < 1e-12);
        assert_eq!(factor.get(0, 1), 0.0);
        assert!((factor.get(1, 0) - 1.0).abs() < 1e-12);
        assert!((factor.get(1, 1) - 2.0_f64.sqrt()).abs() < 1e-12);
        let mut gram = vec![0.0; 4];
        for i in 0..2 {
            for j in 0..2 {
                gram[i * 2 + j] =
                    factor.get(i, 0) * factor.get(j, 0) + factor.get(i, 1) * factor.get(j, 1);
            }
        }
        assert_close(&gram, a.data(), 1e-12);
        let logdet = logdetchol(&factor).unwrap();
        assert!((logdet - 8.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn cholesky_rejects_non_positive_definite() {
        let a = Dense::from_rows(&[&[1.0, 2.0], &[2.0, 1.0]]).unwrap();
        assert_eq!(cholesky(&a), Err(LinAlgError::NonPositiveDefinite));
    }

    #[test]
    fn cholesky_rejects_non_square() {
        let a = Dense::from_rows(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
        assert_eq!(cholesky(&a), Err(LinAlgError::NotSquare));
    }

    #[test]
    fn jitchol_identity_is_identity() {
        let eye = Dense::eye(4);
        let factor = jitchol(&eye).unwrap();
        assert_close(factor.data(), eye.data(), 0.0);
    }

    #[test]
    fn jitchol_singular_uses_smallest_jitter() {
        let a = Dense::from_rows(&[&[1.0, 1.0], &[1.0, 1.0]]).unwrap();
        let before = a.clone();
        let got = jitchol(&a).unwrap();
        assert_eq!(a.data(), before.data());
        let eps = 0.1_f64.powi(10);
        let expected_in = Dense::from_rows(&[&[1.0 + eps, 1.0], &[1.0, 1.0 + eps]]).unwrap();
        let expected = cholesky(&expected_in).unwrap();
        assert_close(got.data(), expected.data(), 1e-12);
    }

    #[test]
    fn jitchol_gives_up_when_jitter_cannot_help() {
        let a = Dense::from_rows(&[&[1.0, 100.0], &[100.0, 1.0]]).unwrap();
        assert_eq!(jitchol(&a), Err(LinAlgError::Failed));
    }

    #[test]
    fn jitchol2_returns_factor_not_input() {
        let a = spd_2x2();
        let factor = jitchol2(&a, JITTER2_DEFAULT).unwrap();
        assert!((factor.get(0, 0) - 2.0).abs() < 1e-12);
        assert!((factor.get(0, 0) - a.get(0, 0)).abs() > 1.0);
    }

    #[test]
    fn jitchol2_single_jitter_on_singular_matrix() {
        let a = Dense::from_rows(&[&[1.0, 1.0], &[1.0, 1.0]]).unwrap();
        let got = jitchol2(&a, JITTER2_DEFAULT).unwrap();
        let eps = JITTER2_DEFAULT;
        let expected_in = Dense::from_rows(&[&[1.0 + eps, 1.0], &[1.0, 1.0 + eps]]).unwrap();
        let expected = cholesky(&expected_in).unwrap();
        assert_close(got.data(), expected.data(), 1e-12);
    }

    #[test]
    fn jitchol2_batch_uses_per_matrix_floor() {
        let ok = spd_2x2();
        let singular = Dense::from_rows(&[&[1.0, 1.0], &[1.0, 1.0]]).unwrap();
        let got = jitchol2_batch(&[ok.clone(), singular], JITTER2_DEFAULT).unwrap();
        let plain = cholesky(&ok).unwrap();
        assert_close(got[0].data(), plain.data(), 1e-12);
        let eps = 1.0e-12 + JITTER2_DEFAULT;
        let expected_in = Dense::from_rows(&[&[1.0 + eps, 1.0], &[1.0, 1.0 + eps]]).unwrap();
        let expected = cholesky(&expected_in).unwrap();
        assert_close(got[1].data(), expected.data(), 1e-12);
    }

    #[test]
    fn trtrs_solves_lower_system() {
        let l = cholesky(&spd_2x2()).unwrap();
        let b = Dense::from_rows(&[&[2.0], &[1.0 + 2.0_f64.sqrt()]]).unwrap();
        let x = trtrs(&l, &b, true).unwrap();
        assert_close(x.data(), &[1.0, 1.0], 1e-12);
    }

    #[test]
    fn trtrs_solves_upper_system() {
        let l = cholesky(&spd_2x2()).unwrap();
        let upper = Dense::from_rows(&[&[l.get(0, 0), l.get(1, 0)], &[0.0, l.get(1, 1)]]).unwrap();
        let b = Dense::from_rows(&[&[2.0], &[2.0_f64.sqrt()]]).unwrap();
        let x = trtrs(&upper, &b, false).unwrap();
        assert_close(x.data(), &[0.5, 1.0], 1e-12);
    }

    #[test]
    fn trtrs_tile_reuses_factor() {
        let eye = Dense::eye(2);
        let b0 = Dense::from_rows(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
        let b1 = Dense::filled(2, 1, 5.0);
        let got = trtrs_tile(&eye, &[b0.clone(), b1.clone()], true).unwrap();
        assert_close(got[0].data(), b0.data(), 0.0);
        assert_close(got[1].data(), b1.data(), 0.0);
    }

    #[test]
    fn trtrs_rejects_shape_mismatch() {
        let eye = Dense::eye(2);
        let b = Dense::filled(3, 1, 1.0);
        assert_eq!(trtrs(&eye, &b, true), Err(LinAlgError::ShapeMismatch));
    }

    #[test]
    fn logdetchol_uses_diagonal_only() {
        let factor = Dense::from_rows(&[&[2.0, 5.0], &[7.0, 3.0]]).unwrap();
        let got = logdetchol(&factor).unwrap();
        assert!((got - 2.0 * (2.0_f64.ln() + 3.0_f64.ln())).abs() < 1e-12);
    }

    #[test]
    fn empty_cholesky_and_logdet() {
        let empty = Dense::eye(0);
        let factor = cholesky(&empty).unwrap();
        assert_eq!(factor.data().len(), 0);
        assert_eq!(logdetchol(&factor).unwrap(), 0.0);
    }
}
