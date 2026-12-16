"""
Tests for stitch.py.

The reference for the inpainting tests is an exact (dense) solution of the block equation

    (C^-1)_xx x = - (C^-1)_xn n,

with C the circulant covariance of the extended timeline [n, x], built explicitly on a small case.
"""
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

import stitch
from stitch import EmbeddingOperator, inpainting_func

# parameters of the small test case
FS = 17.0          # Hz
NET = 50.0         # uK sqrt(s)
FKNEE = 0.1        # Hz
ALPHA = 2.0
FMIN = 1e-8        # Hz
NY, NX = 2048, 512


def make_chunk(n, seed=1, fs=FS, fknee=FKNEE, alpha=ALPHA, fmin=FMIN, white_sigma=2e-4):
    """Non-periodic 1/f noise chunk (white noise filtered in Fourier space)"""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / fs)
    f[0] = f[1]
    transfer = np.sqrt((f**alpha + fknee**alpha) / (f**alpha + fmin**alpha))
    return np.fft.irfft(np.fft.rfft(rng.normal(0, white_sigma, n)) * transfer, n)


def dense_Cinv(n_tot, fs=FS, net=NET, fknee=FKNEE, alpha=ALPHA, fmin=FMIN):
    """Dense inverse of the circulant covariance, C^-1 = F^-1 diag(1/P) F"""
    sigma = net * np.sqrt(fs) / 1e6
    P = stitch._P_oof_func(np.fft.fftfreq(n_tot, d=1 / fs), sigma, fknee, alpha, fmin)
    F_cols = np.fft.fft(np.eye(n_tot), axis=0)
    Cinv = np.real(np.fft.ifft((1 / P)[:, None] * F_cols, axis=0))
    return Cinv, P


def conditional_mean(Cinv, n_obs, y):
    """
    Exact solution of (C^-1)_xx x = -(C^-1)_xn n for the extended timeline [n, x], with n = y of length n_obs.

    Some BLAS builds (e.g. Apple Accelerate) can raise spurious floating-point warnings in the matrix-vector
    product below even though the result is fine. They are silenced here, and the result is asserted to be
    finite instead, so that a genuine overflow or NaN still fails the tests.
    """
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        rhs = -Cinv[n_obs:, :n_obs] @ y
    assert np.all(np.isfinite(rhs)), "non-finite right-hand side in the dense reference solution"
    return np.linalg.solve(Cinv[n_obs:, n_obs:], rhs)


@pytest.fixture(scope="module")
def case():
    y = make_chunk(NY)
    Cinv, _ = dense_Cinv(NY + NX)
    # exact conditional mean, with the extended timeline laid out as [y, x]
    x_dense = conditional_mean(Cinv, NY, y)
    return y, Cinv, x_dense


# ---------------------------------------------------------------- embedding operators

def test_embedding_toy_example_of_the_paper():
    """n_samp = 3, n_ext = 2: the explicit 5x3 and 5x2 matrices of the paper"""
    P_n = EmbeddingOperator([0, 1, 2], 5)
    P_x = EmbeddingOperator([3, 4], 5)

    dense_Pn = np.column_stack([P_n(e) for e in np.eye(3)])
    dense_Px = np.column_stack([P_x(e) for e in np.eye(2)])

    expected_Pn = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0]], dtype=float)
    expected_Px = np.array([[0, 0], [0, 0], [0, 0], [1, 0], [0, 1]], dtype=float)

    np.testing.assert_array_equal(dense_Pn, expected_Pn)
    np.testing.assert_array_equal(dense_Px, expected_Px)


def test_embedding_transpose_is_the_adjoint():
    rng = np.random.default_rng(0)
    P = EmbeddingOperator([0, 1, 5, 9], 12)   # also works for non-contiguous positions
    v, w = rng.normal(size=4), rng.normal(size=12)
    assert np.isclose(P(v) @ w, v @ P.T(w))


def test_embedding_is_an_isometry_and_operators_are_orthogonal():
    rng = np.random.default_rng(0)
    P_y, P_x = stitch._embedding_operators(7, 5)    # (nsamp_x, nsamp_y)
    v = rng.normal(size=5)
    u = rng.normal(size=7)
    np.testing.assert_allclose(P_y.T(P_y(v)), v)    # P^T P = 1
    np.testing.assert_allclose(P_x.T(P_x(u)), u)
    np.testing.assert_allclose(P_x.T(P_y(v)), 0)    # P_x^T P_y = 0
    np.testing.assert_allclose(P_y.T(P_x(u)), 0)


def test_extension_is_appended_to_the_chunk():
    """The extended timeline is [y, x]"""
    P_y, P_x = stitch._embedding_operators(2, 3)    # nsamp_x = 2, nsamp_y = 3
    np.testing.assert_array_equal(P_y(np.array([1.0, 2.0, 3.0])), [1, 2, 3, 0, 0])
    np.testing.assert_array_equal(P_x(np.array([4.0, 5.0])), [0, 0, 0, 4, 5])


def test_embedding_validation():
    with pytest.raises(ValueError):
        EmbeddingOperator([0, 1, 1], 5)             # repeated position
    with pytest.raises(ValueError):
        EmbeddingOperator([0, 5], 5)                # out of range
    with pytest.raises(ValueError):
        EmbeddingOperator([-1, 0], 5)               # out of range
    P = EmbeddingOperator([0, 1], 5)
    with pytest.raises(ValueError):
        P(np.zeros(3))                              # wrong length
    with pytest.raises(ValueError):
        P.T(np.zeros(4))                            # wrong length


# ---------------------------------------------------------------- application of C^-1

def test_Cinv_func_matches_dense_circulant_matrix():
    n = 64
    rng = np.random.default_rng(0)
    # a larger f_min than in the paper keeps the dynamic range of the spectrum small, so that
    # the dense product C @ C^-1 below is not spoiled by round-off
    Cinv, P = dense_Cinv(n, fmin=1e-3)
    w = rng.normal(size=n)
    Pinv = 1 / P
    np.testing.assert_allclose(stitch._Cinv_func(Pinv, w), Cinv @ w, rtol=1e-9, atol=1e-9 * np.abs(Cinv @ w).max())

    # C and C^-1 are inverse of each other
    C = np.real(np.fft.ifft(P[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0))
    np.testing.assert_allclose(C @ Cinv, np.eye(n), atol=1e-8)


# ---------------------------------------------------------------- inpainting

def test_output_length_and_finite():
    y = make_chunk(NY)
    x = inpainting_func(y, NX, NET, FKNEE, ALPHA, FMIN, FS)
    assert x.shape == (NX,)
    assert np.all(np.isfinite(x))


def test_matches_exact_solution(case):
    """Unbinned solution vs the exact solution of (C^-1)_xx x = -(C^-1)_xn n, laid out as [y, x]"""
    y, _, x_dense = case
    x = inpainting_func(y, NX, NET, FKNEE, ALPHA, FMIN, FS, bin_size=1)
    assert np.max(np.abs(x - x_dense)) / np.max(np.abs(x_dense)) < 1e-8


def test_solution_satisfies_the_block_equation(case):
    """The residual of the block equation for the returned extension is small compared with its right-hand side"""
    y, Cinv, _ = case
    x = inpainting_func(y, NX, NET, FKNEE, ALPHA, FMIN, FS, bin_size=1)
    rhs = Cinv[NY:, :NY] @ y
    residual = Cinv[NY:, NY:] @ x + rhs
    assert np.max(np.abs(residual)) / np.max(np.abs(rhs)) < 1e-6


def test_solution_is_linear_in_the_data():
    """Rescaling the chunk (e.g. dividing it by 4 for plotting) only rescales the extension"""
    y = make_chunk(NY)
    x1 = inpainting_func(y, NX, NET, FKNEE, ALPHA, FMIN, FS)
    x4 = inpainting_func(y / 4, NX, NET, FKNEE, ALPHA, FMIN, FS)
    np.testing.assert_allclose(x4, x1 / 4, rtol=1e-6, atol=1e-6 * np.abs(x1).max())


def test_solution_does_not_depend_on_NET():
    """NET only sets the overall normalization of C, which cancels in the conditional mean"""
    y = make_chunk(NY)
    xa = inpainting_func(y, NX, 50.0, FKNEE, ALPHA, FMIN, FS)
    xb = inpainting_func(y, NX, 5.0, FKNEE, ALPHA, FMIN, FS)
    np.testing.assert_allclose(xa, xb, rtol=1e-6, atol=1e-6 * np.abs(xa).max())


def test_bins_last_bin_takes_what_is_left():
    starts, counts, centers = stitch._bins(10, 4)
    np.testing.assert_array_equal(starts, [0, 4, 8])
    np.testing.assert_array_equal(counts, [4, 4, 2])
    np.testing.assert_allclose(centers, [1.5, 5.5, 8.5])      # centers of samples 0-3, 4-7, 8-9

    starts, counts, centers = stitch._bins(8, 4)               # divisible: all bins are full
    np.testing.assert_array_equal(counts, [4, 4])
    np.testing.assert_allclose(centers, [1.5, 5.5])

    starts, counts, centers = stitch._bins(5, 1)               # no binning: centers are the samples
    np.testing.assert_allclose(centers, np.arange(5))


def reference_binned_solution(y, nx, b):
    """
    Independent implementation of the binned problem: loops for the bin means, a dense
    solve on the binned grid (sampling rate FS/b), and a spline through the bin centers.
    The last bin of y and of x takes whatever is left.
    """
    y_b = np.array([y[i:i + b].mean() for i in range(0, len(y), b)])
    nyb = len(y_b)
    nxb = -(-nx // b)
    Cinv, _ = dense_Cinv(nyb + nxb, fs=FS / b)
    x_b = conditional_mean(Cinv, nyb, y_b)
    centers = [i * b + (min(b, nx - i * b) - 1) / 2 for i in range(nxb)]
    return CubicSpline(centers, x_b)(np.arange(nx))


@pytest.mark.parametrize("ny, nx, b", [
    (2048, 512, 8),     # both lengths divisible by the bin size
    (2048, 515, 8),     # extension not divisible
    (2047, 512, 8),     # chunk not divisible
    (2050, 519, 8),     # neither divisible
    (2043, 517, 5),
    (2048, 512, 1),     # no binning
])
def test_binned_solution_matches_dense_solution_of_the_binned_problem(ny, nx, b):
    y = make_chunk(ny)
    x = inpainting_func(y, nx, NET, FKNEE, ALPHA, FMIN, FS, bin_size=b)
    x_ref = reference_binned_solution(y, nx, b)
    assert x.shape == (nx,)
    assert np.max(np.abs(x - x_ref)) / np.max(np.abs(x_ref)) < 1e-6


def test_binning_changes_the_solution_only_slightly(case):
    y, _, _ = case
    x1 = inpainting_func(y, NX, NET, FKNEE, ALPHA, FMIN, FS, bin_size=1)
    x4 = inpainting_func(y, NX, NET, FKNEE, ALPHA, FMIN, FS, bin_size=4)
    assert np.max(np.abs(x4 - x1)) / np.max(np.abs(x1)) < 1e-2


# ---------------------------------------------------------------- argument checks

@pytest.mark.parametrize("kwargs", [
    dict(fknee_hz=-0.1),                # negative knee frequency
    dict(fmin_hz=0.0),                  # f_min must be positive
    dict(fmin_hz=-1e-8),
    dict(bin_size=0),
    dict(bin_size=-2),
])
def test_invalid_arguments_raise(kwargs):
    y = make_chunk(NY)
    args = dict(fknee_hz=FKNEE, fmin_hz=FMIN, bin_size=1)
    args.update(kwargs)
    with pytest.raises(ValueError):
        inpainting_func(y, NX, NET, args["fknee_hz"], ALPHA, args["fmin_hz"], FS, args["bin_size"])


def test_zero_knee_frequency_is_not_supported():
    """With f_knee = 0 the model spectrum vanishes at f = 0, which is rejected (documented limitation)"""
    y = make_chunk(NY)
    with pytest.raises(ValueError, match="positive"):
        inpainting_func(y, NX, NET, 0.0, ALPHA, FMIN, FS)
