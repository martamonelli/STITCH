# STITCH

**STITCH** is a preprocessing step for CMB time-ordered data (TOD) that makes circulant GLS map-making efficient on finite chunks of data. Each noise-only chunk is extended with synthetic samples, drawn so that the extended timeline is statistically consistent with a circulant 1/f noise covariance. Circulant (FFT-based) operators can then be applied to the extended timeline, without the edge effects of a non-periodic chunk.

This repository contains the inpainting routine and a notebook that reproduces the inpainting figures of the paper:

> M. Monelli, G. Patanchon, A. Anand, *Efficient GLS map-making and assessment of 1/f noise impact for future CMB satellite missions*, [arXiv:2610.39581](https://arxiv.org/abs/2610.39581)

## Contents

| file | content |
|---|---|
| `stitch.py` | the inpainting routine, `inpainting_func`, and the embedding operators |
| `stitch_demo.ipynb` | demo notebook: noise power spectra, a toy example, and the dependence of the extension on its length and on the binning factor |
| `tests/` | `pytest` test suite |
| `requirements.txt` | Python dependencies |

## The method in short

A chunk $\mathbf{n}$ of $n_\mathrm{samp}$ samples is extended with $n_\mathrm{ext}$ synthetic samples $\overline{\mathbf{x}}$, giving the extended timeline $[\mathbf{n}, \overline{\mathbf{x}}]$ of length $n_\mathrm{samp}+n_\mathrm{ext}$ (the extension is appended to the chunk). With the embedding operators $\mathcal{P}_n$ (observed samples) and $\mathcal{P}_x$ (synthetic samples), which place the samples of each set at their positions in the extended timeline, the extension solves

$$(\mathcal{P}_x^T C^{-1}\mathcal{P}_x)\,\overline{\mathbf{x}} = -(\mathcal{P}_x^T C^{-1}\mathcal{P}_n)\,\mathbf{n},$$

where $C$ is the circulant covariance of the extended timeline, with the 1/f power spectrum

$$P(f) = \sigma^2\,\frac{f^\alpha + f_\mathrm{knee}^\alpha}{f^\alpha + f_\mathrm{min}^\alpha}.$$

$C^{-1}$ is applied with FFTs and the system is solved with conjugate gradient. In the code the embedding operators are the `EmbeddingOperator` objects of `stitch.py`: calling one embeds a vector in the extended timeline ($\mathcal{P}\mathbf{v}$) and its `.T` method extracts the corresponding samples ($\mathcal{P}^T\mathbf{w}$). No matrix is ever built.

## Installation

The code is a single module, so there is nothing to install: clone the repository and keep `stitch.py` next to the notebook or in your Python path.

```
git clone https://github.com/<user>/STITCH.git
cd STITCH
pip install -r requirements.txt
```

`stitch.py` needs only `numpy` and `scipy`. The notebook also needs `matplotlib`, `jupyter` and `litebird_sim`, which is used to simulate the noise. The notebook is meant to be run with `litebird_sim` **0.16.0** (pinned in `requirements.txt`). The seeded noise realizations of the two chunks it uses are the same, to floating-point precision, with 0.16.0 and 0.18.0. The tests were run with Python 3.13. If LaTeX is installed, the figures use it for labels; otherwise matplotlib's own math rendering is used.

## Quick start

```python
import numpy as np
from stitch import inpainting_func

sampling_rate_hz = 17.0
tod = ...    # a noise-only chunk, 1-D array

x = inpainting_func(
    tod,
    nsamp_x=2**14,                 # length of the extension
    net_detector_ukrts=50.0,       # NET [uK sqrt(s)]
    fknee_hz=0.1,
    alpha=2,
    fmin_hz=1e-8,
    sampling_rate_hz=sampling_rate_hz,
    bin_size=8,                    # optional: bin the chunk before solving (default 1)
)

extended_tod = np.concatenate([tod, x])    # [n, x]: the extension is appended to the chunk
```

`bin_size` averages the chunk in bins of that many samples before solving, which speeds up the computation. The solution is then interpolated back to the original sampling with a cubic spline through the centers of the bins. The last bin of the chunk and the last bin of the extension take whatever is left, so neither `len(tod)` nor `nsamp_x` needs to be a multiple of `bin_size`.

## Demo notebook

`stitch_demo.ipynb` produces, in `output/`:

| figure | content |
|---|---|
| `Pfs` | noise power spectra for varying $f_\mathrm{knee}$ and $\alpha$ |
| `toy_inp` | a noise-only TOD chunk and its synthetic extension |
| `inp_length` | extensions for different inpainting lengths |
| `bin_size` | extensions for different binning factors |

The two noise-only chunks are simulated with `litebird_sim` and fixed seeds, so the realizations are the ones of the paper.

## Tests

```
pytest
```

The tests check the embedding operators (including the toy example of the paper), the application of $C^{-1}$ against an explicit circulant matrix, and the inpainting against the exact solution of the block equation obtained by dense linear algebra on a small case. The binned solution is checked against an independent dense solve of the binned problem, for lengths that are and are not multiples of `bin_size`. They also check that the solution is linear in the data and independent of the NET.

## Notes and limitations

- `fknee_hz` must be non-negative and `fmin_hz` positive. `fknee_hz = 0` is not supported: the model spectrum vanishes at $f=0$ and an error is raised.
- The NET only sets the overall normalization of the covariance, which cancels in the solution: the extension does not depend on it, and it scales linearly with the data.
- Gaps or flagged samples inside a chunk are not handled yet. With the embedding operators, they would be treated by changing the positions of the observed and synthetic samples in the extended timeline.
- Binning (`bin_size > 1`) is an approximation. With `bin_size=1` the extension agrees with the exact solution of the block equation to numerical precision, and the tests check this. With binning, the code solves the binned problem exactly, but the binned problem differs from the unbinned one. In small test cases (a chunk of 2048 samples) the difference ranged from a few 10⁻³ to several 10⁻² of the extension's amplitude, depending on the chunk and on `bin_size` (4 to 8), so check it for your noise parameters and chunk length.
- A last bin that is shorter than `bin_size` has a different noise level from the others, and the circulant model on the binned grid does not account for this. The effect is limited to one bin; it has not been quantified separately.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{Monelli:2026stitch,
  author        = {Monelli, Marta and Patanchon, Guillaume and Anand, Avinash},
  title         = {Efficient {GLS} map-making and assessment of $1/f$ noise impact for future {CMB} satellite missions},
  year          = {2026},
  eprint        = {2610.39581},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.CO}
}
```

## License

MIT, see [LICENSE](LICENSE).
