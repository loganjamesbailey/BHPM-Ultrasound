# Rust port of BHPM-Ultrasound

Partial port of the Gaussian-process numerical core. The neural hidden-physics model, the finite-difference wave solver, and the experiment scripts stay in Python.

Every claim below is labeled **VERIFIED** or **UNVERIFIED**.

## Status

- Origin repository: `https://origin.cursor.com/nebulaaudio/BHPM-Ultrasound`. **VERIFIED** as the `origin` remote's repository path (the remote URL's credentials are not recorded here).
- Group: AI/ML tooling. This is a third-party fork of Steven Atkinson's BHPM-Ultrasound. **VERIFIED** by `setup.py` (`author` Steven Atkinson, `url` `https://github.com/sdatkinson/BHPM-Ultrasound`) and by the GitHub read-only fork `https://github.com/loganjamesbailey/BHPM-Ultrasound`.
- Original language: Python, using JAX and PyTorch. **VERIFIED** by the sources under `bhpm/` and `examples/`, and by `requirements-jax.txt` (`jax==0.2.7`).
- Branch: `rust-port`, cut from `master`. `master` is not modified by this work.
- License: MIT, unchanged. Copyright (c) 2019 Steven Atkinson. **VERIFIED** by reading `LICENSE`. This port does not relicense the repository. Rust sources point at that same `LICENSE`.
- Crate: `bhpm`, edition 2021, `publish = false`. No third-party crates.

## What was ported

The routines in `bhpm/jax_code/functions.py`, `bhpm/jax_code/distributions.py`, the RBF kernel in `bhpm/jax_code/models/kernels.py`, and the KL formula in `bhpm/jax_code/models/sparse_layer.py`.

| Python | Rust |
| --- | --- |
| `functions.cholesky` | `cholesky` |
| `functions.jitchol` | `jitchol` |
| `functions.jitchol2` | `jitchol2`, `jitchol2_batch` |
| `functions.logdetchol` | `logdetchol` |
| `functions.trtrs` | `trtrs`, `trtrs_tile` |
| `distributions.mvnorm_logpdf` | `mvnorm_logpdf` |
| `sparse_layer.kl` (the scalar formula) | `kl_zero_mean_gaussian` |
| `kernels._squared_distance`, `kernels.rbf` | `squared_distance`, `rbf_apply`, `rbf_diag`, `rbf_single` |
| `util.rmse`, `util.clip_up` (primal only) | `rmse`, `clip_up` |

`tests/test_jax_code/test_functions.py` checks three identities: `logdetchol(I_3) == 0`, `cholesky(I_3)` runs, and `trtrs(I_3, ones(3, 2))` keeps the right-hand side's shape. The Rust tests cover those and also closed forms (a 2×2 factor, a triangular solve, normal log-densities, KL values, RBF values). **VERIFIED:** NumPy 1.26.4 agrees with those closed forms (`cholesky([[4, 2], [2, 3]])` is `[[2, 0], [1, sqrt(2)]]`, its log-determinant is `ln 8`, the identity log-determinant is `0`, and solving with `I` returns the right-hand side). The Rust tests assert those values directly. They do not call NumPy.

## What was not ported

The rest of the model needs JAX autodiff, `jax.experimental.stax`, `jax.experimental.optimizers`, PyTorch, Matplotlib, and ultrasound `.mat` files that are not in the git tree.

- **VERIFIED:** `ultrasound_data/` is listed in `.gitignore` and is not present in the checkout. Both loaders (`bhpm/ultrasound/data.py`, `examples/finite_difference/main.py`) read `wvf.mat` from that tree.
- **VERIFIED:** `bhpm/ultrasound/model.py` builds `utt`, `div`, and `grad_sq` with `jax.grad` over a sine MLP, then trains with `jax.experimental.optimizers.adam`.
- **VERIFIED:** `examples/finite_difference/main.py` is a PyTorch conv-Laplacian time stepper tied to the same missing waveforms.
- **UNVERIFIED:** whether the Google Drive folder linked from `README.md` is still reachable. It was not downloaded.

Porting those pieces would be a new autodiff stack and a data dependency, not a translation of a pure function. The tested numerical core above is what the GP layers call into.

## Differences from the Python numerical core

- `jitchol` retries when the factorization fails, including a non-positive pivot. The Python function only caught `RuntimeError` until this branch; see `REVIEW.md`.
- `jitchol2` returns the factor on success. The previous `lax.cond` false branch returned the original matrix. The Python function on this branch was updated to the single-operand `lax.cond` used by `jax==0.2.7`. **UNVERIFIED** by running JAX.
- `kl_zero_mean_gaussian` uses the standard one-half factor on the trace and the quadratic term. `sparse_layer.kl` was updated to match. Published training curves used the unscaled terms. Restoring those two coefficients is required to reproduce that ELBO. **VERIFIED** by reading the previous expression and by the NumPy KL value cited in `REVIEW.md`.
- Squared distances are sums of squared coordinate differences. The Python expansion at `bhpm/jax_code/models/kernels.py:24` can go slightly negative because `clip_up` is commented out.
- `rmse` returns an error on an empty slice or a length mismatch. NumPy's mean of an empty slice is NaN.
- If `jitchol2`'s single jittered attempt is still not positive definite, Rust returns `Err`. The Python `lax.cond` path returns whatever `cholesky` returns, which can be NaN when JAX does not raise.
- `clip_up` is only the primal (negative values become zero, NaN stays NaN). The custom JAX JVP is not ported.
- RBF parameters are the values after the `exp` transform. The Python wrapper stores `raw_variance` and `raw_scales` and transforms them on apply.

## Tests

```bash
cargo test --offline
```

**VERIFIED** in this workspace (rustc 1.83.0, cargo 1.83.0): 33 passed, 0 failed, 0 ignored. `cargo clippy --offline --all-targets -- -D warnings` completed with no warnings. Python tests were not run: JAX and the ultrasound data are not installed. **UNVERIFIED:** `pytest` on this branch.

`python3 -m py_compile` succeeded for the edited Python modules. `bash -n configure.bash` succeeded. **VERIFIED.**

## Inbound mirror

Detach was attempted before any push of `rust-port`. Nothing was synced toward GitHub (`origin repo mirror sync` was not run).

`origin repo mirror status --json org,name,mirrorStatus,activeJob,lastJob` exited 1. **VERIFIED** from the command's stderr:

```
Error: Your Origin token is not scoped for nebulaaudio/BHPM-Ultrasound. This is a limit on the token, not on your account's access to the repository.
```

`origin repo mirror detach --yes --json org,name,detached` exited 1 with the same stderr. **VERIFIED.** Mirror status after that attempt is **UNVERIFIED** (the status command never returned a `mirrorStatus`). The first `--json` invocation, without field names, also failed, asking for comma-separated fields. That earlier failure is why the commands above name the fields.

The failed detach was followed by `git push -u origin rust-port` (no `--force`), as specified for that case. **VERIFIED:** the push exited 0 and created `rust-port` on the Origin remote. The server reply also printed a GitHub compare URL (`https://github.com/loganjamesbailey/BHPM-Ultrasound/pull/new/rust-port`). No pull request was opened.

Because detach did not run, the inbound mirror copied that push to GitHub. **VERIFIED:** `GET /repos/loganjamesbailey/BHPM-Ultrasound/branches/rust-port` returned `rust-port` at `ccdf77b27a1f8e23943039c7ee4d43430d730f3d`. That branch was not deleted or rewritten afterward. **VERIFIED:** GitHub `master` was still `96cc9a686e9371e82314acf321c9d8dd19dd5f36` after the push, the same commit as local `master`. No force-push was used. Detach is still blocked by the token scope, so a later commit that only updates this section is expected to be mirrored the same way. `master` was not checked out for that commit.

## Scope that stays blocked

The full BHPM (SIREN field, sparse GP layer, physics loss, finite-difference inversion, figures) is not a Rust program on this branch. The physics negative log-likelihood at `bhpm/ultrasound/model.py:283` is also numerically inconsistent (see `REVIEW.md`, critical item 4) and was left unchanged rather than replaced with a guessed scale. No deploy, DNS change, or registry publish was done (`publish = false`). The GitHub fork was not pushed, deleted, archived, or rewritten.
