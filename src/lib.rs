// Copyright (c) 2019 Steven Atkinson
//
// Numerical routines ported from the BHPM-Ultrasound Python package.
// Licensed under the MIT License. See LICENSE at the repository root.

//! Numerical core of Bayesian Hidden Physics Models.
//!
//! This crate ports the linear-algebra and kernel routines that the Gaussian
//! process layers call, and that `tests/test_jax_code/test_functions.py` covers:
//! Cholesky factorization (including the jitter retries), triangular solves,
//! the log-determinant of a Cholesky factor, the multivariate normal log
//! density, the standard normal-prior KL, and the RBF kernel.
//!
//! It does not port the JAX neural nets, the ultrasound data pipeline, or the
//! finite-difference wave solver. See `PORT.md`.

mod distributions;
mod kernels;
mod linalg;
mod matrix;

pub use distributions::{kl_zero_mean_gaussian, mvnorm_logpdf};
pub use kernels::{clip_up, rbf_apply, rbf_diag, rbf_single, rmse, squared_distance, RbfParams};
pub use linalg::{
    cholesky, jitchol, jitchol2, jitchol2_batch, logdetchol, trtrs, trtrs_tile, LinAlgError,
    JITTER2_DEFAULT,
};
pub use matrix::Dense;
