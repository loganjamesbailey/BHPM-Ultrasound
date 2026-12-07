// Copyright (c) 2019 Steven Atkinson
//
// Licensed under the MIT License. See LICENSE at the repository root.

//! Gaussian log-density and KL divergence built on the Cholesky primitives.

use crate::linalg::{logdetchol, trtrs, LinAlgError};
use crate::matrix::Dense;

/// Log-density of `N(loc, scale_tril scale_tril^T)` at `x`.
///
/// Matches `bhpm.jax_code.distributions.mvnorm_logpdf`, including the
/// `(loc - x)` residual. The sign does not matter once the residual is squared.
pub fn mvnorm_logpdf(x: &[f64], loc: &[f64], scale_tril: &Dense) -> Result<f64, LinAlgError> {
    let n = x.len();
    if loc.len() != n || scale_tril.nrows() != n || scale_tril.ncols() != n {
        return Err(LinAlgError::ShapeMismatch);
    }
    let log_det = logdetchol(scale_tril)?;
    let constant = -0.5 * (n as f64) * (2.0 * std::f64::consts::PI).ln() - 0.5 * log_det;
    let diff: Vec<f64> = loc.iter().zip(x.iter()).map(|(m, xi)| m - xi).collect();
    let residual = Dense::new(n, 1, diff)?;
    let solved = trtrs(scale_tril, &residual, true)?;
    let quadratic: f64 = solved.data().iter().map(|v| v * v).sum();
    Ok(constant - 0.5 * quadratic)
}

/// `KL(q || p)` for `p = N(0, K)` and `q = N(q_mu, q_sqrt q_sqrt^T)`.
///
/// `chol_k` and `q_sqrt` are lower Cholesky factors. The value is
///
/// `0.5 * (tr(K^{-1} S) + q_mu^T K^{-1} q_mu - n + logdet K - logdet S)`.
///
/// `sparse_layer.kl` omitted the `0.5` on the trace and quadratic terms.
/// This function uses the standard coefficients. The Python function on this
/// branch was updated to match.
pub fn kl_zero_mean_gaussian(
    chol_k: &Dense,
    q_mu: &[f64],
    q_sqrt: &Dense,
) -> Result<f64, LinAlgError> {
    let n = chol_k.nrows();
    if chol_k.ncols() != n || q_sqrt.nrows() != n || q_sqrt.ncols() != n || q_mu.len() != n {
        return Err(LinAlgError::ShapeMismatch);
    }
    let log_dets = 0.5 * (logdetchol(chol_k)? - logdetchol(q_sqrt)?);
    let solved_factor = trtrs(chol_k, q_sqrt, true)?;
    let trace: f64 = solved_factor.data().iter().map(|v| v * v).sum();
    let mean = Dense::new(n, 1, q_mu.to_vec())?;
    let solved_mean = trtrs(chol_k, &mean, true)?;
    let quadratic: f64 = solved_mean.data().iter().map(|v| v * v).sum();
    let constant = -0.5 * (n as f64);
    Ok(log_dets + 0.5 * trace + 0.5 * quadratic + constant)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::cholesky;

    fn assert_close(got: f64, expected: f64, tol: f64) {
        assert!(
            (got - expected).abs() <= tol,
            "got {got} expected {expected} (tol {tol})"
        );
    }

    #[test]
    fn standard_normal_logpdf_at_zero() {
        let eye = Dense::eye(2);
        let got = mvnorm_logpdf(&[0.0, 0.0], &[0.0, 0.0], &eye).unwrap();
        let expected = -(2.0 * std::f64::consts::PI).ln();
        assert_close(got, expected, 1e-12);
    }

    #[test]
    fn standard_normal_logpdf_off_origin() {
        let eye = Dense::eye(2);
        let got = mvnorm_logpdf(&[1.0, 0.0], &[0.0, 0.0], &eye).unwrap();
        let expected = -(2.0 * std::f64::consts::PI).ln() - 0.5;
        assert_close(got, expected, 1e-12);
    }

    #[test]
    fn correlated_logpdf_matches_hand_solve() {
        let covariance = Dense::from_rows(&[&[4.0, 2.0], &[2.0, 3.0]]).unwrap();
        let factor = cholesky(&covariance).unwrap();
        let got = mvnorm_logpdf(&[1.0, -1.0], &[0.0, 0.0], &factor).unwrap();
        let expected = -(2.0 * std::f64::consts::PI).ln() - 0.5 * 8.0_f64.ln() - 0.5 * 1.375;
        assert_close(got, expected, 1e-12);
    }

    #[test]
    fn mvnorm_rejects_bad_shapes() {
        let eye = Dense::eye(2);
        assert_eq!(
            mvnorm_logpdf(&[0.0], &[0.0, 0.0], &eye),
            Err(LinAlgError::ShapeMismatch)
        );
    }

    #[test]
    fn kl_identical_standard_normals_is_zero() {
        let eye = Dense::eye(3);
        let mu = [0.0, 0.0, 0.0];
        let got = kl_zero_mean_gaussian(&eye, &mu, &eye).unwrap();
        assert_close(got, 0.0, 1e-12);
    }

    #[test]
    fn kl_shifted_standard_normal() {
        let eye = Dense::eye(2);
        let got = kl_zero_mean_gaussian(&eye, &[3.0, 4.0], &eye).unwrap();
        assert_close(got, 0.5 * 25.0, 1e-12);
    }

    #[test]
    fn kl_scaled_covariance() {
        // q = N(0, 2), p = N(0, 1). KL = 0.5 * (2 - 1 + 0 - ln 2).
        let prior = Dense::eye(1);
        let q = Dense::from_rows(&[&[2.0_f64.sqrt()]]).unwrap();
        let got = kl_zero_mean_gaussian(&prior, &[0.0], &q).unwrap();
        let expected = 0.5 * (1.0 - 2.0_f64.ln());
        assert_close(got, expected, 1e-12);
    }

    #[test]
    fn kl_non_diagonal_prior() {
        let covariance = Dense::from_rows(&[&[4.0, 2.0], &[2.0, 3.0]]).unwrap();
        let chol_k = cholesky(&covariance).unwrap();
        let q = Dense::eye(2);
        let got = kl_zero_mean_gaussian(&chol_k, &[1.0, -1.0], &q).unwrap();
        // tr(K^{-1}) = 7/8, quadratic form = 11/8, logdet K = ln 8.
        let expected = 0.5 * (7.0 / 8.0 + 11.0 / 8.0 - 2.0 + 8.0_f64.ln());
        assert_close(got, expected, 1e-12);
    }
}
