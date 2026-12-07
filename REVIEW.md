# Review

Findings are ranked critical, high, medium, low. Each claim is labeled **VERIFIED** or **UNVERIFIED**. Line numbers refer to this branch.

The Rust numerical core (`src/`) was checked with `cargo test --offline` (33 passed) and `cargo clippy --offline --all-targets -- -D warnings` (clean). **VERIFIED** in this workspace. No critical defect remains in that crate. The open critical item is in the Python physics loss, which was not given a guessed replacement.

## Critical

1. **Fixed.** `configure.bash:7` — the setup script used to run `rm -rf ${DIR}` when `venv/` already existed. `DIR` is not the venv variable (`VDIR` is). **VERIFIED:** replaying those two lines in a temp directory, with `DIR` pointed at a scratch path and `venv/` present, deleted that path. With `DIR` unset, `rm -rf` was a no-op (exit 0), so the hazard is an inherited `DIR`, not an empty expansion. The script now removes `"${VDIR}"` only.

2. **Fixed.** `bhpm/jax_code/functions.py:26` — `jitchol` recovered from failure only on `RuntimeError`. A failed factorization is `LinAlgError`, and `numpy.linalg.LinAlgError` is not a `RuntimeError` (**VERIFIED:** `issubclass(numpy.linalg.LinAlgError, RuntimeError)` is false under NumPy 1.26.4). The jitter loop therefore never ran for the error LAPACK actually raises. **UNVERIFIED** at runtime against `jax==0.2.7` (JAX is not installed; `requirements-jax.txt` pins a CUDA `jaxlib`). The helper now treats `RuntimeError` and any `LinAlgError` in the MRO as a failed factor. The Rust `jitchol` retries on a non-positive pivot and is covered by `src/linalg.rs` tests.

3. **Fixed.** `bhpm/jax_code/models/sparse_layer.py:88` — the variational KL used `0.5` on the log-determinants and the dimension term, but not on the trace or the quadratic term. The standard KL of `N(mu, S)` against `N(0, K)` is `0.5 * (tr(K^{-1} S) + mu^T K^{-1} mu - n + logdet K - logdet S)`. **VERIFIED** by reading the previous coefficients and by a NumPy evaluation of that formula (for `K = [[4, 2], [2, 3]]`, `S = I`, `mu = [1, -1]`, the value is about `1.1647`). The Rust `kl_zero_mean_gaussian` asserts the same case. This changes the BHPM ELBO relative to the code that produced the paper; bit-for-bit reproduction of those runs needs the old unscaled trace and quadratic terms.

4. **Open.** `bhpm/ultrasound/model.py:271` computes `rhs_std = a * a * f_std` and the negative-log-likelihood at `bhpm/ultrasound/model.py:283` and `bhpm/ultrasound/model.py:289` never uses it. The scale passed to `norm.logpdf` is `f_std + lik_scale`. `jax.scipy.stats.norm.logpdf` squares `scale` (**VERIFIED** by reading `jax/_src/scipy/stats/norm.py` at tag `jax-v0.2.7`), so `scale` is a standard deviation. `lik_scale` for the GP root is the likelihood `"noise"` value, and `bhpm/jax_code/models/likelihoods.py:30` adds that value to a covariance, which is variance units. The residual `lhs` is `utt`, while `f_std` is the scale of `f` before multiplication by `a^2`. For the wave root, `wave()` already returns `exp(param)` as that second output and the loss adds `exp(param)` again. **UNVERIFIED** by executing training. Not changed: a replacement scale (noise on `f` versus noise on `utt`, added in quadrature or not) is not fixed by the code, and a guessed formula would change the paper's objective without an oracle.

## High

1. **Fixed.** `bhpm/jax_code/functions.py:87` — `jitchol2` called `lax.cond` with five arguments. On `jax==0.2.7` that still binds to the deprecated form (`pred, true_operand, true_fun, false_operand, false_fun`). **VERIFIED** by reading `jax/_src/lax/control_flow.py` at tag `jax-v0.2.7`: the false branch applies `false_fun` to `false_operand`, and the old call passed the original matrix and `lambda _x: _x`. A successful factorization therefore returned the input, not the factor. The current call uses the single-operand form and `_keep` returns the factor. **UNVERIFIED** by executing JAX. Training uses `jitchol`, not `jitchol2` (the import at `bhpm/jax_code/models/sparse_layer.py:18` is unused). The Rust `jitchol2` test checks that a matrix whose factor is not itself returns the factor (`L_00 = 2`, not `4`).

2. **Fixed.** `examples/hpm/train.py:48` — `--model-type` is `type=str` with choices `ipinn` and `bhpm`, but the default was the integer `1`. Argparse does not coerce defaults. **VERIFIED:** a copy of that parser yields `type int`, `value 1`, and `1` is not in the dispatch dict, so `examples/hpm/train.py:118` would raise `KeyError`. Figure scripts pass `--model-type` explicitly, so those commands were unaffected. The default is now `"bhpm"`.

3. **Fixed.** `bhpm/jax_code/models/gp_conditional.py:82` — the dense conditional covariance called `k(params_input, xs, xs)` instead of `k_input`. The diagonal branch already used `k_input`. In-repo callers do not pass a distinct input kernel, so existing calls are unchanged. **VERIFIED** by reading the function.

4. **Fixed.** `bhpm/jax_code/models/sparse_layer.py:233` — `sample_fun_fun` called `gaussian_fun(..., condition=True)`. `condition` is replacement data, not a flag, so the `else` branch would try to unpack a bool. **VERIFIED** by reading `gaussian_fun` (`bhpm/jax_code/models/sparse_layer.py:142`). No in-repo caller uses `sample_function`. The call now omits `condition`.

5. **Fixed.** `README.md:11` — the crack dataset directory was documented without the `1` that both loaders use (`bhpm/ultrasound/data.py:49`, `examples/finite_difference/main.py:115`). A download laid out as the old README described would not be found. **VERIFIED** by comparing those strings.

6. **Open.** `tests/test_demos.py:41` — the demo test imports `examples.jax.mo_kernel`. That module is not in the tree. **VERIFIED** by listing `examples/` (only `finite_difference/`, `hpm/`, and the bash runners). `pytest` collection of that test fails once JAX imports succeed. Not executed here.

7. **Open.** `examples/finite_difference/main.py:460` — the wave step writes the source into `u[-1]` and `u[-2]` in place. That tensor is an intermediate in `simulate`, which is differentiated by `loss.backward()` at `examples/finite_difference/main.py:517`. **UNVERIFIED** whether this PyTorch version errors or returns the wrong gradient (PyTorch was not run).

## Medium

1. **Fixed.** `bhpm/ultrasound/model.py:613` — an unknown differential operator did `return ValueError(...)`, so the operator tuple held an exception object instead of raising. It now raises. **VERIFIED** by reading the branch. Valid operators are unchanged.

2. **Fixed.** `bhpm/jax_code/models/fcnn.py:180` — `loss_fun` left `loss` unbound when `reduce` was neither `"sum"` nor `"mean"`. It now raises `ValueError`. **VERIFIED** by reading the function.

3. **Open.** `bhpm/ultrasound/data.py:76` sets `t_scale = 0.02` microseconds. `examples/finite_difference/main.py:153` sets `t_scale = 1.0 / 5.0` and comments that this is 5 MHz sampling. The filenames say 5 MHz. **VERIFIED** that the two loaders disagree by 10×. **UNVERIFIED** which value the experiments used.

4. **Open.** `README.md:15` and `README.md:17` name `requirements-explicit.txt` and `requirements.txt`. The only requirements file in the tree is `requirements-jax.txt`. **VERIFIED** by listing the repository root.

5. **Open.** `bhpm/jax_code/models/gp.py:36` — a constant input coordinate makes a length scale of zero, and the line that replaced those zeros is commented out. Division by that scale in the RBF kernel is then non-finite. **VERIFIED** by reading the comment and `bhpm/jax_code/models/kernels.py:137`.

6. **Open.** `bhpm/jax_code/models/kernels.py:24` — squared distance uses the expanded form and the `clip_up` call is commented out with `FIXME`, so the Gram matrix can go slightly negative. `bhpm/jax_code/util.py:12` implements `clip_up` with `jax.custom_transforms`, which is not the JAX 0.2 API surface used everywhere else. **VERIFIED** by reading both. The Rust kernel sums squared differences instead, so finite inputs stay non-negative.

7. **Open.** `bhpm/jax_code/models/transforms.py:81` — `lower_cholesky` inverse does `log(diag + 1e-14)` for every diagonal entry, not only non-positive ones, so the inverse of a healthy factor is biased. **VERIFIED** by reading the function.

8. **Open.** `bhpm/jax_code/models/likelihoods.py:30` — `np.eye(*cov.shape)` is a batch of identities only for a 2-D covariance. A stacked `(batch, n, n)` covariance gets the wrong noise term. **VERIFIED** by reading the expression. **UNVERIFIED** that any caller passes a 3-D covariance.

9. **Open.** `bhpm/jax_code/models/gp.py:143` — the GP marginal likelihood calls `cholesky`, ignoring the `safe=True` path that prediction uses (`jitchol` at `bhpm/jax_code/models/gp.py:27`). An ill-conditioned training matrix raises instead of being jittered. That may be intentional (jitter would bias the likelihood). **VERIFIED** by reading both call sites.

10. **Open.** `bhpm/jax_code/models/gp_conditional.py:97` — `mean` and `cov` are assigned only when `alpha.ndim` is 2 or 3. Any other rank raises `UnboundLocalError`. The two rank checks are separate `if`s, not `elif`. **VERIFIED** by reading the function. The in-repo kernel returns rank 2.

11. **Open.** `bhpm/jax_code/models/fcnn.py:167` — when `batch_size` is set, the permutation is taken over `n` (the full dataset size argument) and then used to index the provided `inputs`, which may be shorter than `n`. **VERIFIED** by reading the slice. Callers in `bhpm/ultrasound/model.py` do not pass `batch_size`.

12. **Open.** `examples/hpm/train.py:95`, `bhpm/jax_code/models/gp.py:179`, and `examples/hpm/post_process.py:97` load parameters with `pickle.load`. That executes whatever the file contains. **VERIFIED** by reading the calls. Acceptable only for files the operator produced.

13. **Open.** `bhpm/jax_code/util.py:109` — the k-means fallback perturbs points with the global NumPy RNG, so a retry is not tied to the JAX key. **VERIFIED** by reading the call.

14. **Open.** `requirements-jax.txt` pins `jax==0.2.7` and `jaxlib==0.1.57+cuda110`. The model imports `jax.experimental.stax` and `jax.experimental.optimizers` (`bhpm/ultrasound/model.py:9`). Those modules are gone on current JAX. **VERIFIED** by reading the pin and the import. **UNVERIFIED** by trying a newer JAX.

## Low

1. **Open.** `tests/test_jax_code/test_functions.py:20` — `test_cholesky` calls the function and asserts nothing. `test_trtrs` checks shape only (`tests/test_jax_code/test_functions.py:29`). The Rust tests check the identity factor and the identity solve.

2. **Open.** `bhpm/jax_code/models/sparse_layer.py:216` — `apply_fun` splits `rng_sample` and then draws noise with the parent `rng`. **VERIFIED** by reading the split and the `normal` call.

3. **Open.** `bhpm/ultrasound/model.py:339` — `train_test_split` splits off `rng_perm` and permutes with the parent key. **VERIFIED** by reading the two lines.

4. **Open.** `bhpm/jax_code/models/sparse_layer.py:227` — `params = deepcopy(params)` sits after `raise NotImplementedError`, so it never runs. **VERIFIED** by reading the block.

5. **Open.** `README.md:3` — the paper link is `https://arxiv.org/abs/FIXME`. **VERIFIED** by reading the line.

6. **Open.** `.github/workflows/pythonpackage.yml:15` — checkout and setup-python use the `@v1` actions. **VERIFIED** by reading the workflow.

7. **Open.** `tests/test_torch.py:11` — `except:` swallows every failure while probing for PyTorch, including `KeyboardInterrupt`. **VERIFIED** by reading the handler.

8. **Open.** Several file headers name a different file than the path (`bhpm/jax_code/models/gp_conditional.py` says `gp_core.py`, `bhpm/jax_code/models/kernels.py` says `matrix.py`, `bhpm/ultrasound/data.py` says `ultrasound.py`). **VERIFIED** by reading the first lines. No behavior change.

9. **Open.** `setup.py:8` — `install_requires` is empty, so `pip install .` does not install JAX, NumPy, or PyTorch. **VERIFIED** by reading `setup.py`. The README expects a separate requirements install.
