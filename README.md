# eb-relations

Empirical relations for the radii and masses of main-sequence stars, calibrated on detached eclipsing binaries (Rowan et al. 2026). Given an effective temperature, a metallicity, and either a surface gravity or a mean density, the relations return $\log R$ and $\log M$.

## Install

```bash
pip install .
```

Prediction needs numpy, pandas and scipy. Sampling a new fit also needs emcee (`pip install .[mcmc]`).

## Predict a radius and mass

```python
from ebrelations import predict

predict(5772, 0.0, logg=4.438)
```

```
     logR  logR_err    logM  logM_err       R   R_err       M   M_err  in_range
0  0.0061    0.0085  0.0122    0.0171  1.0142  0.0199  1.0285  0.0404      True
```

The inputs can be arrays, so a table of targets is one call:

```python
result = predict(targets.teff, targets.mh, logg=targets.logg,
                 teff_err=targets.teff_err, mh_err=targets.mh_err, logg_err=targets.logg_err)
```

For transiting planet hosts, give the mean stellar density (log10, solar units) in place of the gravity:

```python
predict(5772, 0.0, logrho=0.0)
```

`model='8-term'` is the default; `model='14-term'` selects the larger model.

The errors add three pieces in quadrature: the input errors propagated through the relation, the uncertainty in the coefficients (from 1000 posterior draws), and the intrinsic scatter of the relation. With no input errors given, the error is the last two only.

`in_range` is False where the inputs fall outside the box spanned by the calibration sample. The relations are polynomials and should not be extrapolated.

| Input | Range |
| --- | --- |
| $T_{\rm eff}$ | 3819 to 38019 K |
| $\log g$ | 3.52 to 4.74 |
| $\log \rho$ (solar) | -1.92 to 0.55 |
| [M/H] | -2.51 to +0.55 |

The calibrators all have $M > 0.6\ M_\odot$, and most are near solar metallicity with $0.8 < M/M_\odot < 3$.

## The relations

$$\log R = \sum_i b_i\, f_i(X, Y, Z)$$

with $X = \log T_{\rm eff} - 3.8$, $Z = [{\rm M/H}]$, and $Y = \log g - 4.2$ or $Y = \log \rho$. The 8-term model uses $1, X, Y, Z, X^2, Y^2, Z^2, YZ$; the 14-term model adds $X^3, XY, XY^2, XZ, X^2Z, XYZ$. The mass follows from the radius:

$$\log M = 2 \log R + \log g - 4.438 \qquad {\rm or} \qquad \log M = 3 \log R + \log \rho$$

The coefficients are in `ebrelations/data/relations.json` at full precision (the tables in the paper round them), and are available as `ebrelations.relations`.

## Refit the relations

`ebrelations/data/eb_sample.csv` is the calibration sample of the paper, one row per star (605 stars in 321 systems). `EmpiricalRelation` fits a polynomial to it with the likelihood of the paper, which marginalizes over the true temperature, gravity and metallicity of each star:

```python
import pandas as pd
from ebrelations import EmpiricalRelation
from ebrelations.predict import data_dir

eb_sample = pd.read_csv(data_dir + '/eb_sample.csv')
terms = ['1', 'X', 'Y', 'Z', 'X2', 'Y2', 'Z2', 'YZ']

relation = EmpiricalRelation(eb_sample, terms).setup_likelihood()
relation.fit_maximum_posterior()
relation.run_mcmc(n_walkers=64, n_steps=20000, burnin=1000)   #the settings of the paper
```

The maximum-posterior fit takes about 20 seconds. The MCMC with the settings of the paper takes hours; a shorter chain is enough to try it.

To fit a different sample, pass a frame with the same columns:

| Column | |
| --- | --- |
| `system` | Name shared by the components of a binary; they share one true [M/H] |
| `teff`, `teff_err` | Effective temperature in K |
| `logT` | $\log_{10}$ of `teff` |
| `met`, `met_err` | [M/H] |
| `has_met` | False where [M/H] is not measured; the star then gets a population prior |
| `logg` | Dynamical $\log g$, from the mass and radius |
| `logrho` | $\log M - 3 \log R$, for fits with `y='logrho'` |
| `logR`, `logR_err` | $\log_{10}$ radius in solar units |
| `logM`, `logM_err` | $\log_{10}$ mass in solar units |

`component` in the shipped sample is for reference and is not used by the fit.

`examples/quickstart.ipynb` runs all of the above.

## Tests

```bash
pytest tests
```

checks the shipped coefficients, intrinsic scatters and the predicted radius and mass of the Sun against the values printed in the paper.
