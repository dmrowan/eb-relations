#!/usr/bin/env python

import numpy as np
import pickle
from numpy.polynomial.hermite import hermgauss
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp


#Dom Rowan 2026

'''
Polynomial empirical relations for stellar radius and mass

The relation is

    log R = sum_i b_i f_i(X, Y, Z)

with X = log Teff - X0, Y = log g - Y0 and Z = [M/H] - Z0, and the f_i drawn
from basis_terms. Y can instead be the log of the mean density in solar
units (y='logrho').

Only log R is fit. Because every calibrator is an eclipsing binary with a
dynamical log g, log M = 2 log R + log g - 4.438 holds exactly, so the mass
relation follows from the radius relation without a second fit.

An EmpiricalRelation is one polynomial form on one sample. It holds the
frame, the terms and the pivots, and after a fit the coefficients. Two fits
are available: weighted least squares at the measured inputs with an
intrinsic scatter, and the marginal likelihood with the true inputs
integrated out, sampled with emcee. In the marginal likelihood the true
metallicity is one unknown per system, shared by both components of a
binary.
'''

#log g = log M - 2 log R + logg_sun_constant with M and R in solar units.
#This is log10(G M_sun / R_sun^2) in cgs; the paper quotes it rounded to 4.438
logg_sun_constant = 4.438067627303133

#the pivots of the paper: near the center of the EB sample, where the
#coefficients are least correlated and the linear terms are the slopes at a
#typical star. Predictions do not depend on this choice
default_pivots = {'X0': 3.80, 'Y0': 4.20, 'Z0': 0.0}

#the minimum Teff error in K in the errors-in-variables likelihood: a quoted
#error below it is raised to it, a larger one is left alone
default_teff_floor = 50.0

#every term the relations can use: name -> (function of (X, Y, Z), latex)
basis_terms = {
        '1':    (lambda X, Y, Z: np.ones_like(X),  '1'),
        'X':    (lambda X, Y, Z: X,                'X'),
        'X2':   (lambda X, Y, Z: X**2,             'X^2'),
        'X3':   (lambda X, Y, Z: X**3,             'X^3'),
        'X4':   (lambda X, Y, Z: X**4,             'X^4'),
        'Y':    (lambda X, Y, Z: Y,                'Y'),
        'Y2':   (lambda X, Y, Z: Y**2,             'Y^2'),
        'Y3':   (lambda X, Y, Z: Y**3,             'Y^3'),
        'Z':    (lambda X, Y, Z: Z,                'Z'),
        'Z2':   (lambda X, Y, Z: Z**2,             'Z^2'),
        'XY':   (lambda X, Y, Z: X*Y,              'X Y'),
        'X2Y':  (lambda X, Y, Z: X**2*Y,           'X^2 Y'),
        'XY2':  (lambda X, Y, Z: X*Y**2,           'X Y^2'),
        'XZ':   (lambda X, Y, Z: X*Z,              'X Z'),
        'X2Z':  (lambda X, Y, Z: X**2*Z,           'X^2 Z'),
        'YZ':   (lambda X, Y, Z: Y*Z,              'Y Z'),
        'XYZ':  (lambda X, Y, Z: X*Y*Z,            'X Y Z')}


def design_matrix(terms, logT, logg, met, pivots):

    '''
    The basis functions evaluated at the inputs, one column per term

    Works on any shape: a vector of stars gives (n_stars, n_terms), a grid
    of quadrature nodes gives (n_stars, n_nodes, n_terms).

    Parameters
    ----------
    terms: list of str
        Keys of basis_terms
    logT, logg, met: arrays
    pivots: dict
        X0, Y0, Z0

    Returns
    ----------
    A: array with a trailing axis of length n_terms
    '''

    logT = np.asarray(logT, dtype=float)

    X = logT - pivots['X0']
    Y = np.asarray(logg, dtype=float) - pivots['Y0']
    Z = np.asarray(met, dtype=float) - pivots['Z0']

    return np.stack([ basis_terms[t][0](X, Y, Z) for t in terms ], axis=-1)

class EmpiricalRelation:

    '''
    One polynomial relation for log R on one sample

    Parameters
    ----------
    df: pandas.DataFrame
        Per-component frame with logR, logR_err, logM_err, logT, teff,
        teff_err, logg, met, met_err, has_met and system. None for a
        relation with given coefficients and no calibration sample
    terms: list of str
        Keys of basis_terms
    pivots: dict
        X0, Y0, Z0. Defaults to default_pivots
    coefficients: array
        Fix the coefficients instead of fitting them, for a published
        relation
    fit_quantity: str
        The column the relation predicts, logR or logM. Its error column is
        fit_quantity + '_err'. The marginal likelihood fit is for logR only
    y: str
        The column used as the gravity coordinate Y: logg, or logrho (log
        of the mean density in solar units). Y0 in pivots is in the same
        units

    Attributes
    ----------
    terms, pivots, n_terms, fit_quantity, y
    k: the power of R in the Y coordinate, 2 for log g (M/R^2) and 3 for
        log rho (M/R^3); it sets the Y error and its covariance with log R
    df: the sample, or None. Gains a system_index column, an integer per
        row numbering the systems, used to combine the components of a
        binary in the marginal likelihood
    n_systems: int, or None
    A: the design matrix at the measured inputs, or None
    coefficients: array, or None until a fit is made
    coefficient_errors, covariance: from the fit, or None
    sigma_int: the intrinsic scatter, or None
    sigma_int_err: its Laplace error from fit_maximum_posterior, or None
    rms, log_likelihood, bic, aic: from the fit, or None
    fit_method: 'least_squares', 'maximum_posterior' or 'mcmc', saying
        which fit the current coefficients came from, or None
    sampler: the emcee sampler of the last run_mcmc, or None
    burnin, lnprob_cutoff: applied whenever the chain is read; set by
        run_mcmc or load_mcmc_chain and changeable afterwards
    posterior_samples: the flattened chain after burn-in and cutoff, one
        column per term plus sigma_int, set by get_mcmc_chain, or None
    share_metallicity: whether the marginal likelihood uses one true [M/H]
        per system (set by setup_likelihood), or None
    unmeasured_met_prior: (mean, sigma) of the Gaussian prior applied to
        the true [M/H] of systems without a measurement, set by
        setup_likelihood, or None
    unmeasured_met_prior_source: 'sample' when setup_likelihood computed
        the prior from the measured systems, 'given' when it was passed in,
        or None
    sigma_int_prior_scale: the error scale of the prior on sigma_int
        (compute_log_prior): the median error on the fit quantity over the
        sample, or the value given to setup_likelihood
    node_design, node_d2: the quadrature arrays built by setup_likelihood,
        or None
    node_log_weights_XY, node_log_weights_Z: the log node weights for the
        inner (Teff, log g) sum and the outer [M/H] sum, or None
    Sigma_11_meas, Sigma_12, Sigma_22: the entries of the per-star (log R,
        log g) covariance matrix, without sigma_int, or None
    '''

    def __init__(self, df=None, terms=None, pivots=None, coefficients=None, fit_quantity='logR',
                 y='logg'):

        if terms is None:
            raise ValueError('terms is required')
        if fit_quantity not in ('logR', 'logM'):
            raise ValueError(f'fit_quantity must be logR or logM, not {fit_quantity}')
        if y not in ('logg', 'logrho'):
            raise ValueError(f'y must be logg or logrho, not {y}')

        self.terms = list(terms)
        self.n_terms = len(self.terms)
        self.pivots = dict(default_pivots if pivots is None else pivots)
        self.fit_quantity = fit_quantity
        self.y = y
        #the power of R in the Y coordinate: g ~ M/R^2 and rho ~ M/R^3, so
        #Y = log M - k log R (+ const). It sets the Y error and its
        #covariance with log R, and the factor on the radius coefficients in
        #the implied mass relation
        self.k = 2 if y == 'logg' else 3

        self.df = None
        self.A = None
        self.n_systems = None
        if df is not None:
            self.df = df.reset_index(drop=True)
            self.A = design_matrix(self.terms, self.df.logT.values, self.df[self.y].values,
                                   self.df.met.values, self.pivots)
            #an integer per row numbering the systems, so the components of a
            #binary can be added together in the marginal likelihood
            self.df['system_index'], system_names = pd.factorize(self.df.system)
            self.n_systems = len(system_names)

        self.coefficients = None
        self.coefficient_errors = None
        self.covariance = None
        self.sigma_int = None
        self.sigma_int_err = None
        self.rms = None
        self.log_likelihood = None
        self.bic = None
        self.aic = None
        self.fit_method = None
        self.sampler = None
        self.burnin = 0
        self.lnprob_cutoff = -np.inf
        self.posterior_samples = None

        self.n_nodes = None
        self.share_metallicity = None
        self.unmeasured_met_prior = None
        self.unmeasured_met_prior_source = None
        #the error scale of the prior on sigma_int: the median per-star error,
        #below which the scatter is unconstrained (compute_log_prior)
        self.sigma_int_prior_scale = None
        if self.df is not None:
            self.sigma_int_prior_scale = float(np.median(self.df[self.fit_quantity + '_err']))
        self.node_design = None
        self.node_log_weights_XY = None
        self.node_log_weights_Z = None
        self.node_d2 = None
        self.Sigma_11_meas = None
        self.Sigma_12 = None
        self.Sigma_22 = None

        if coefficients is not None:
            self.coefficients = np.asarray(coefficients, dtype=float)
            if len(self.coefficients) != self.n_terms:
                raise ValueError(f'{len(self.coefficients)} coefficients for {self.n_terms} terms')

    def predict(self, logT, logg, met):

        '''
        The fit quantity (log R, or log M) from the relation at the given
        inputs

        Parameters
        ----------
        logT, logg, met: float or array
            log Teff, log g and [M/H]

        Returns
        ----------
        prediction: float or array
        '''

        if self.coefficients is None:
            raise ValueError('no coefficients: fit the relation first')

        A = design_matrix(self.terms, logT, logg, met, self.pivots)

        #np.dot rather than @: numpy 2.2 on Apple's Accelerate BLAS raises
        #spurious divide-by-zero warnings from matmul on ordinary inputs
        return np.dot(A, self.coefficients)

    def compute_residuals(self, df=None):

        '''
        Measured fit quantity minus the relation at the measured inputs,
        using the current coefficients

        Parameters
        ----------
        df: pandas.DataFrame
            Frame with the fit quantity, logT, logg and met. Defaults to
            the calibration sample

        Returns
        ----------
        residuals: array
            One per row, in the order of the frame
        '''

        if df is None:
            if self.df is None:
                raise ValueError('no sample: pass a frame')
            df = self.df

        return df[self.fit_quantity].values - self.predict(df.logT.values, df[self.y].values, df.met.values)

    def compute_mass_relation(self):

        '''
        The mass relation implied by this radius relation

        log M = 2 log R + log g - logg_sun_constant, so the radius
        coefficients double, the linear log g coefficient gains exactly 1
        (log g = Y + Y0), and the constant gains Y0 - logg_sun_constant. If
        the basis has no linear Y term one is appended. The result is exact
        for every calibrator, since their log g is dynamical.

        Returns
        ----------
        mass_relation: EmpiricalRelation
            fit_quantity logM, on the same sample and pivots, with
            coefficient_errors doubled where they exist
        '''

        if self.fit_quantity != 'logR':
            raise ValueError('the mass relation is derived from a logR relation')
        if self.coefficients is None:
            raise ValueError('no coefficients: fit the relation first')

        terms = list(self.terms)
        coefficients = self.k*self.coefficients
        if 'Y' not in terms:
            terms.append('Y')
            coefficients = np.append(coefficients, 0.0)

        coefficients[terms.index('Y')] += 1.0
        #log rho is in solar units, so it carries no constant
        coefficients[terms.index('1')] += self.pivots['Y0'] - (logg_sun_constant if self.y == 'logg' else 0.0)

        mass_relation = EmpiricalRelation(self.df, terms, self.pivots, coefficients, fit_quantity='logM', y=self.y)

        if self.coefficient_errors is not None:
            errors = self.k*self.coefficient_errors
            if 'Y' not in self.terms:
                errors = np.append(errors, 0.0)
            mass_relation.coefficient_errors = errors

        return mass_relation

    def coefficient_table(self):

        '''
        The coefficients as a frame with one row per term

        The symbol is b for the radius relation, a for the
        mass relation. Errors and significances are NaN for a relation
        with given coefficients

        Returns
        ----------
        table: pandas.DataFrame
            Columns term, latex, the coefficient, its error, significance
        '''

        if self.coefficients is None:
            raise ValueError('no coefficients: fit the relation first')

        symbol = 'b' if self.fit_quantity == 'logR' else 'a'

        errors = self.coefficient_errors
        if errors is None:
            errors = np.full(self.n_terms, np.nan)

        with np.errstate(divide='ignore', invalid='ignore'):
            significance = np.abs(self.coefficients) / errors

        return pd.DataFrame({
                'term': self.terms,
                'latex': [ basis_terms[t][1] for t in self.terms ],
                symbol: self.coefficients,
                symbol + '_err': errors,
                'significance': significance})
    def fit_least_squares(self, sigma_int=None):

        '''
        Weighted least squares at the measured inputs, with an intrinsic
        scatter found by maximum likelihood

        The weights are 1 / (err^2 + sigma_int^2), with err the measurement
        error of the fit quantity alone; input errors are not propagated.
        At each trial sigma_int the coefficients are the weighted least
        squares solution, and the Gaussian likelihood of the residuals is
        maximized over sigma_int by a bounded search in log sigma_int.
        Without sigma_int the fit would be dominated by the few stars with
        0.1 per cent radii. Coefficient errors come from the inverse normal
        matrix at the final weights and are not rescaled.

        Parameters
        ----------
        sigma_int: float
            Hold the intrinsic scatter fixed instead of fitting it

        Returns
        ----------
        self
        '''

        if self.df is None:
            raise ValueError('no sample to fit')

        y = self.df[self.fit_quantity].values
        y_err = self.df[self.fit_quantity + '_err'].values
        A = self.A
        n_stars = len(y)

        #the coefficients for given weights, and the log likelihood of the
        #residuals with those weights
        def solve(variance):
            sqrt_weights = 1.0 / np.sqrt(variance)
            coefficients, *_ = np.linalg.lstsq(A * sqrt_weights[:, None], y * sqrt_weights, rcond=None)
            residuals = y - np.dot(A, coefficients)
            log_likelihood = -0.5 * np.sum(residuals**2 / variance + np.log(2*np.pi*variance))
            return coefficients, residuals, log_likelihood

        if sigma_int is None:
            #search in log sigma so the bounds span 1e-5 to 0.5 dex evenly
            solution = minimize_scalar(lambda log_sigma: -solve(y_err**2 + np.exp(2*log_sigma))[2],
                                       bounds=(np.log(1e-5), np.log(0.5)),
                                       method='bounded', options={'xatol': 1e-4})
            sigma_int = float(np.exp(solution.x))

        variance = y_err**2 + sigma_int**2
        coefficients, residuals, log_likelihood = solve(variance)

        A_weighted = A / np.sqrt(variance)[:, None]
        covariance = np.linalg.inv(np.dot(A_weighted.T, A_weighted))

        self.coefficients = coefficients
        self.coefficient_errors = np.sqrt(np.diag(covariance))
        self.covariance = covariance
        self.sigma_int = sigma_int
        self.rms = float(np.sqrt(np.mean(residuals**2)))
        self.log_likelihood = float(log_likelihood)

        #k = n_terms + 1 for the scatter parameter
        n_parameters = self.n_terms + 1
        self.bic = -2*self.log_likelihood + n_parameters*np.log(n_stars)
        self.aic = -2*self.log_likelihood + 2*n_parameters
        self.fit_method = 'least_squares'

        return self
    def setup_likelihood(self, n_nodes=9, teff_floor=default_teff_floor, correlate_logg=True,
                         share_metallicity=True, unmeasured_met_prior=None, input_errors=True,
                         sigma_int_prior_scale=None, verbose=True):

        '''
        Builds the quadrature grid the marginal likelihood sums over

        The true Teff, log g and [M/H] of each star are integrated out by
        Gauss-Hermite quadrature: n_nodes trial values per input, spaced
        around the measurement in units of its error, and every
        combination of the three (n_nodes^3 per star). Everything that
        does not depend on the coefficients or sigma_int is computed here
        once, in four steps: the entries of the per-star (log R, log g)
        covariance matrix, the node weights, the design matrix at every
        node, and the log g departure at every node.
        compute_log_likelihood then only multiplies by the coefficients,
        forms the two-dimensional Gaussian in the radius and log g
        departures, and sums.

        The true metallicity is one unknown per system: the two components
        of a binary are evaluated at the same trial [M/H], and their
        integrands are multiplied before the sum over metallicity nodes.
        The node grid is the same
        as for independent stars; only the order of summation in
        compute_log_likelihood differs, so the nodes are stored with the
        metallicity index outermost and the weights in two pieces.

        Stars without a metallicity have no measurement term; their true
        [M/H] is constrained by a population prior instead, a Gaussian
        that enters the grid exactly as a measurement would.

        Parameters
        ----------
        n_nodes: int
            Gauss-Hermite nodes per input. Plain placement on the
            measurement Gaussian, so more are needed than the adaptive
            scheme would use: the per-star likelihood converges by 5, the
            shared-metallicity one by 9, the value used in the paper.
            5 is adequate for exploration
        teff_floor: float
            Minimum Teff error in K
        correlate_logg: bool
            Treat the measured log R and log g as sharing the radius error
            (True) or as independent (False)
        share_metallicity: bool
            One true [M/H] per system (True) or one per star (False, the
            control case)
        unmeasured_met_prior: tuple of float
            (mean, sigma) of the Gaussian prior for systems without a
            metallicity. Defaults to the robust prior of the paper: the
            median of the measured metallicities in the sample, one value
            per system, and a width of their interquartile range / 1.349
        input_errors: bool
            False sets every input error to zero, which collapses the grid
            onto the measured inputs and must reproduce the least squares
            fit. A check, not a mode to use
        sigma_int_prior_scale: float
            Error scale of the prior on sigma_int (compute_log_prior): the
            prior is log-uniform above it and flat below it. Defaults to
            the median log R error of the sample, set when the relation
            was built. A sample without errors has a
            median of zero, and the prior is then plain log-uniform
        verbose: bool
            Print the adopted prior and how many systems it applies to

        Returns
        ----------
        self
        '''

        if self.df is None:
            raise ValueError('no sample')
        if self.fit_quantity != 'logR':
            raise ValueError('the marginal likelihood is for logR relations only')

        df = self.df
        n_stars = len(df)
        self.n_nodes = n_nodes
        self.share_metallicity = share_metallicity

        #the widths of the three measurement Gaussians, used by steps 1 and 3.
        #The log g error is rebuilt from the mass and radius errors because
        #the covariance needs the two pieces separately
        sigma_R = df.logR_err.values
        sigma_M = df.logM_err.values
        sigma_X = np.maximum(df.teff_err.values, teff_floor) / df.teff.values / np.log(10)
        sigma_Y = np.sqrt(sigma_M**2 + self.k**2*sigma_R**2)

        #a measured [M/H] is a Gaussian at the measurement; an unmeasured
        #one is the population prior, which has the same form. Z_center is
        #the measured value where there is one and the prior mean where not
        has_met = df.has_met.values.astype(bool)
        if unmeasured_met_prior is None:
            #a metallicity is a system property, so count each system once
            population = df[has_met].drop_duplicates('system').met.values
            q25, q50, q75 = np.percentile(population, [25, 50, 75])
            unmeasured_met_prior = (q50, (q75 - q25)/1.349)
            self.unmeasured_met_prior_source = 'sample'
        else:
            self.unmeasured_met_prior_source = 'given'
        self.unmeasured_met_prior = tuple(float(v) for v in unmeasured_met_prior)
        if sigma_int_prior_scale is not None:
            self.sigma_int_prior_scale = float(sigma_int_prior_scale)
        Z_center = np.where(has_met, df.met.values, self.unmeasured_met_prior[0])
        sigma_Z = np.where(has_met, df.met_err.values, self.unmeasured_met_prior[1])

        if verbose:
            n_unmeasured = df.system[~has_met].nunique()
            n_measured = df.system[has_met].nunique()
            origin = (f'from the {n_measured} measured systems' if self.unmeasured_met_prior_source == 'sample'
                      else 'given')
            print(f'[M/H] prior for the {n_unmeasured} systems without a metallicity: '
                  f'N({self.unmeasured_met_prior[0]:+.3f}, {self.unmeasured_met_prior[1]:.3f}), {origin}')

        if not input_errors:
            sigma_X = np.zeros(n_stars)
            sigma_Y = np.zeros(n_stars)
            sigma_Z = np.zeros(n_stars)
            Z_center = df.met.values

        #sharing the metallicity assumes both components of a system see the
        #same [M/H] Gaussian, so that a metallicity node means the same value
        #for both. True for the loaders here; refuse a frame where it is not
        if share_metallicity:
            for system, rows in df.groupby('system').indices.items():
                if len(rows) > 1 and (np.ptp(Z_center[rows]) > 0 or np.ptp(sigma_Z[rows]) > 0):
                    raise ValueError(f'{system}: components have different metallicity centers or '
                                     f'widths; share_metallicity needs one [M/H] per system')

        #step 1: build the covariance entries per star
        #the (log R, log g) covariance matrix, one per star:
        #    Sigma = [[sigma_R^2 + sigma_int^2,  -2 sigma_R^2           ],
        #             [-2 sigma_R^2,             sigma_M^2 + 4 sigma_R^2]]
        #The off-diagonal entry is there because log g is computed from the
        #radius, so a radius error enters log g multiplied by -2. sigma_int
        #changes at every likelihood call, so it is left out of Sigma_11 here
        #and added there. For log rho (y='logrho') the same holds with k = 3
        #in place of 2: -3 sigma_R^2 and sigma_M^2 + 9 sigma_R^2, written
        #below with self.k. With input_errors off there is no log g error and
        #Sigma_22 is set to one with no covariance, so the marginal divided
        #out in log_likelihood is a constant
        self.Sigma_11_meas = sigma_R**2
        self.Sigma_22 = np.where(sigma_Y > 0, sigma_Y**2, 1.0)
        if correlate_logg and input_errors:
            self.Sigma_12 = -self.k*sigma_R**2
        else:
            self.Sigma_12 = np.zeros(n_stars)

        #step 2: get the Gauss-Hermite nodes and weights
        #hermgauss is written for the weight exp(-t^2); for a unit Gaussian
        #the nodes are scaled by sqrt(2) and the weights normalized to sum to
        #one. The nodes are in units of the standard deviation
        raw_nodes, raw_weights = hermgauss(n_nodes)
        nodes = raw_nodes * np.sqrt(2.0)
        log_weights = np.log(raw_weights / np.sqrt(np.pi))

        #the list of every combination of one node from each axis, n_nodes^3
        #rows of three offsets in units of sigma. The metallicity index is
        #outermost, so a star's nodes reshape to (n_nodes, n_nodes^2): one
        #block of (Teff, log g) combinations per trial metallicity. The
        #weights are kept in two pieces to match: the (Teff, log g) product
        #for the inner sum and the metallicity weight for the outer sum
        t_X, t_Y, t_Z = [], [], []
        for l in range(n_nodes):
            for j in range(n_nodes):
                for k in range(n_nodes):
                    t_X.append(nodes[j])
                    t_Y.append(nodes[k])
                    t_Z.append(nodes[l])
        t_X, t_Y, t_Z = np.array(t_X), np.array(t_Y), np.array(t_Z)

        self.node_log_weights_XY = np.array([ log_weights[j] + log_weights[k]
                                              for j in range(n_nodes) for k in range(n_nodes) ])
        self.node_log_weights_Z = log_weights.copy()

        #step 3: build the design matrix at every node
        #the trial true inputs of every star at every node, one row per star:
        #the measurement (or prior center) plus sigma times the offsets from
        #step 2. (n_stars, n_nodes^3) each
        n_combinations = len(t_X)
        X_T = np.empty((n_stars, n_combinations))
        Y_T = np.empty((n_stars, n_combinations))
        Z_T = np.empty((n_stars, n_combinations))
        for i in range(n_stars):
            X_T[i] = df.logT.values[i] + sigma_X[i] * t_X
            Y_T[i] = df[self.y].values[i] + sigma_Y[i] * t_Y
            Z_T[i] = Z_center[i] + sigma_Z[i] * t_Z

        #the basis functions there, (n_stars, n_nodes^3, n_terms). Same
        #matrix as self.A, at the hypothetical inputs instead of the measured
        #ones; the prediction at every node is then node_design @ coefficients
        self.node_design = design_matrix(self.terms, X_T, Y_T, Z_T, self.pivots)

        #step 4: store d_2 at every node
        #the log g departure d_2 = measured - true, (n_stars, n_nodes^3)
        self.node_d2 = np.empty((n_stars, n_combinations))
        for i in range(n_stars):
            self.node_d2[i] = df[self.y].values[i] - Y_T[i]

        return self

    def compute_log_likelihood(self, theta):

        '''
        Log marginal likelihood of the sample, with the true inputs
        integrated out by the quadrature grid from setup_likelihood

        For every star and every node: the model radius from the
        coefficients, the two departures d_1 = measured - model radius and
        d_2 = measured - trial log g, the two-dimensional Gaussian in
        (d_1, d_2) with the star's covariance matrix, divided by the log g
        measurement Gaussian that the Y nodes already account for. Then the weighted sum
        over the nodes in two stages: over each star's (Teff, log g) nodes
        at every trial metallicity, then, with share_metallicity, the
        components of a system combined, then over the metallicity nodes.
        Finally the sum
        over systems.

        Parameters
        ----------
        theta: array
            The coefficients followed by ln sigma_int

        Returns
        ----------
        log_like: float
        '''

        if self.node_design is None:
            raise ValueError('run setup_likelihood first')

        coefficients = np.asarray(theta[:-1], dtype=float)
        sigma_int = np.exp(theta[-1])

        #the covariance matrix with sigma_int put back, per star
        Sigma_11 = self.Sigma_11_meas + sigma_int**2
        Sigma_12 = self.Sigma_12
        Sigma_22 = self.Sigma_22
        det_Sigma = Sigma_11*Sigma_22 - Sigma_12**2

        #the two departures at every node, (n_stars, n_nodes^3):
        #d_1 = R_i - R_M needs the model radius, node_design . coefficients;
        #d_2 = Y_i - Y_T was stored
        #the product is done on node_design reshaped to one row per (star, node),
        #(n_stars*n_nodes^3, n_terms), so that numpy hands it to BLAS; np.dot on
        #the 3D array uses a slower generic loop. The reshape is a view, not a copy
        n_stars, n_combinations, n_terms = self.node_design.shape
        #numpy on Apple's Accelerate BLAS raises spurious floating-point warnings
        #from matmul on ordinary inputs
        with np.errstate(all='ignore'):
            model_R = self.node_design.reshape(n_stars*n_combinations, n_terms) @ coefficients
        model_R = model_R.reshape(n_stars, n_combinations)
        d_1 = self.df.logR.values[:, None] - model_R
        d_2 = self.node_d2

        #the per-star matrix entries broadcast down each star's row of nodes
        Sigma_11 = Sigma_11[:, None]
        Sigma_12 = Sigma_12[:, None]
        Sigma_22 = Sigma_22[:, None]
        det_Sigma = det_Sigma[:, None]

        #the quadratic form d^T Sigma^-1 d of a 2x2 matrix, written out
        quadratic_form = (Sigma_22*d_1**2 - 2*Sigma_12*d_1*d_2 + Sigma_11*d_2**2) / det_Sigma

        #log of the two-dimensional Gaussian in (d_1, d_2)
        log_gaussian_2d = -0.5*quadratic_form - 0.5*np.log(det_Sigma) - np.log(2*np.pi)

        #log of the log g measurement Gaussian in d_2 alone, divided out
        #because the Y nodes and weights already account for it
        log_gaussian_Y = -0.5*d_2**2/Sigma_22 - 0.5*np.log(2*np.pi*Sigma_22)

        #the log of the integrand at every node of every star
        log_integrand = log_gaussian_2d - log_gaussian_Y

        #the inner sum over each star's (Teff, log g) nodes at each of its
        #trial metallicities, in log space so tiny values do not underflow:
        #ln I_i(Z_l), (n_stars, n_nodes)
        n_stars = len(self.df)
        log_integrand = log_integrand.reshape(n_stars, self.n_nodes, self.n_nodes**2)

        #ln w_j + ln w_k + ln g at every (Teff, log g) node
        log_terms = log_integrand + self.node_log_weights_XY

        #logsumexp over the last axis, written out: subtract each row's largest term
        #before exponentiating, so the largest exponent is 0 and the sum cannot
        #underflow, then add it back after the log
        log_max = log_terms.max(axis=2)
        log_inner = log_max + np.log(np.exp(log_terms - log_max[:, :, None]).sum(axis=2))

        #the product of the components of a system at each trial
        #metallicity, as a sum of logs: (n_systems, n_nodes). Skipped for
        #independent stars
        if self.share_metallicity:
            log_inner_system = np.zeros((self.n_systems, self.n_nodes))
            np.add.at(log_inner_system, self.df.system_index.values, log_inner)
            log_inner = log_inner_system

        #the outer sum over the metallicity nodes, then over systems (or
        #stars)
        log_like = logsumexp(log_inner + self.node_log_weights_Z, axis=1)

        return float(log_like.sum())

    def compute_log_prior(self, theta):

        '''
        Log prior: flat on every coefficient within +/- 100, and on the
        scatter

            p(sigma_int) ~ 1 / sqrt(s^2 + sigma_int^2),  s = sigma_int_prior_scale

        between 1e-4 and 0.5. Above s this is 1/sigma_int, the log-uniform
        prior on a scale; below s it is flat in sigma_int. The likelihood
        only sees the total per-star scatter sqrt(err^2 + sigma_int^2), so
        once sigma_int is below the typical error it stops being
        constrained, and a prior that kept rising as 1/sigma_int there
        would pile the posterior against the lower bound. With s set to
        that typical error the turnover sits where the data run out and
        the bound plays no part. s is the median error on the fit
        quantity over the sample (set in __init__), so a sample without
        errors has s = 0 and the prior is exactly log-uniform.

        The sampler works in ln sigma_int, so the density carries the
        Jacobian: p(ln sigma_int) = sigma_int p(sigma_int). The bounds are
        broad enough that neither is approached by a fit; the lower one
        is still needed to keep the box finite for the optimizer and the
        walkers

        Parameters
        ----------
        theta: array
            The coefficients followed by ln sigma_int

        Returns
        ----------
        log_prior: float
            ln sigma_int - 0.5 ln(s^2 + sigma_int^2) inside the bounds,
            -inf outside. 0 everywhere inside when s = 0
        '''

        coefficients = theta[:-1]
        ln_sigma_int = theta[-1]

        if not (np.log(1e-4) < ln_sigma_int < np.log(0.5)):
            return -np.inf
        if np.any(np.abs(coefficients) > 100):
            return -np.inf

        sigma_int = np.exp(ln_sigma_int)
        return ln_sigma_int - 0.5*np.log(self.sigma_int_prior_scale**2 + sigma_int**2)

    def compute_log_posterior(self, theta):

        '''
        Log posterior: log prior plus log marginal likelihood. This is
        what the maximum-posterior fit maximizes and what emcee samples.
        The likelihood is skipped when the prior is -inf

        Parameters
        ----------
        theta: array
            The coefficients followed by ln sigma_int

        Returns
        ----------
        log_posterior: float
        '''

        log_prior = self.compute_log_prior(theta)
        if not np.isfinite(log_prior):
            return -np.inf

        return log_prior + self.compute_log_likelihood(theta)

    def fit_maximum_posterior(self, sigma_int=None, laplace_errors=True, start=None):

        '''
        Maximizes the log posterior of the marginal likelihood with
        Nelder-Mead, starting from the least squares fit

        The least squares coefficients and scatter are a good start
        because the input errors move them by at most about one error bar.
        A single Nelder-Mead pass is not trusted: with many terms the
        simplex can collapse and stop several units of log posterior short
        of the maximum while reporting success. The optimizer is therefore
        restarted from its own answer, which rebuilds a full-sized simplex
        there, until a pass no longer raises the log posterior.
        The optimum replaces the coefficients and sigma_int. The
        coefficient errors and covariance come from a Laplace
        approximation: the inverse of the numerical Hessian of the
        negative log posterior at the optimum, which treats the posterior
        as Gaussian there (run_mcmc gives the errors without that
        assumption; the two agree to about one per cent here). rms is
        recomputed at the measured inputs, and log_likelihood, bic and
        aic come from the marginal likelihood at the optimum.

        Parameters
        ----------
        sigma_int: float
            Hold the intrinsic scatter fixed and optimize the coefficients
            only. The Hessian is then over the coefficients
            alone
        laplace_errors: bool
            Compute the Laplace errors. About 2 n^2 likelihood calls for n
            parameters; False leaves the errors None
        start: array
            Start the optimizer here instead of at the least squares fit:
            the coefficients in the order of self.terms followed by
            ln sigma_int (the coefficients alone if sigma_int is held
            fixed). Used to refit a model that stalled, starting from a
            smaller model's solution with the extra coefficients at zero

        Returns
        ----------
        self
        '''

        if self.node_design is None:
            raise ValueError('run setup_likelihood first')

        #the least squares start, on a copy so this object's state is not
        #disturbed if a fit is already in place
        start_fit = EmpiricalRelation(self.df, self.terms, self.pivots, y=self.y).fit_least_squares()
        options = {'xatol': 1e-7, 'fatol': 1e-7, 'maxiter': 40000, 'maxfev': 40000}

        if sigma_int is None:
            objective = lambda theta: -self.compute_log_posterior(theta)
            point = np.append(start_fit.coefficients, np.log(start_fit.sigma_int))
        else:
            ln_sigma_int = np.log(sigma_int)
            objective = lambda b: -self.compute_log_posterior(np.append(b, ln_sigma_int))
            point = start_fit.coefficients

        if start is not None:
            point = np.asarray(start, dtype=float)

        #Nelder-Mead can stall short of the maximum in many dimensions and
        #still report success, so it is restarted from its own answer until
        #a pass raises the log posterior by less than 0.001. The test is
        #written so that a value that is not finite also ends the loop
        previous = np.inf
        while True:
            result = minimize(objective, point, method='Nelder-Mead', options=options)
            if not previous - result.fun >= 1e-3:
                break
            point, previous = result.x, result.fun
        if not result.success:
            print(f'fit_maximum_posterior: {result.message}')

        theta = result.x if sigma_int is None else np.append(result.x, ln_sigma_int)

        self.coefficients = theta[:-1].copy()
        self.sigma_int = float(np.exp(theta[-1]))
        self.fit_method = 'maximum_posterior'

        #Laplace errors: central finite-difference Hessian of -ln posterior
        #at the optimum, steps of a tenth of the least squares errors (and
        #0.01 in ln sigma_int), covariance its inverse
        self.coefficient_errors = None
        self.covariance = None
        if laplace_errors:
            #the same objective and free parameters as the fit above
            point = result.x
            step = 0.1*start_fit.coefficient_errors
            if sigma_int is None:
                step = np.append(step, 0.01)
            n = len(point)
            hessian = np.empty((n, n))
            f0 = objective(point)
            for i in range(n):
                for j in range(i, n):
                    e_i = np.zeros(n); e_i[i] = step[i]
                    e_j = np.zeros(n); e_j[j] = step[j]
                    if i == j:
                        hessian[i, i] = (objective(point + e_i) - 2*f0 + objective(point - e_i)) / step[i]**2
                    else:
                        hessian[i, j] = (objective(point + e_i + e_j) - objective(point + e_i - e_j)
                                         - objective(point - e_i + e_j) + objective(point - e_i - e_j)) / (4*step[i]*step[j])
                        hessian[j, i] = hessian[i, j]
            try:
                covariance = np.linalg.inv(hessian)
                if np.all(np.diag(covariance)[:self.n_terms] > 0):
                    self.covariance = covariance[:self.n_terms, :self.n_terms]
                    self.coefficient_errors = np.sqrt(np.diag(self.covariance))
                    #the last parameter is ln sigma_int, so its Laplace error
                    #scales to sigma_int itself by the chain rule
                    if sigma_int is None and covariance[-1, -1] > 0:
                        self.sigma_int_err = float(self.sigma_int*np.sqrt(covariance[-1, -1]))
                else:
                    print('fit_maximum_posterior: Hessian not positive definite, no Laplace errors')
            except np.linalg.LinAlgError:
                print('fit_maximum_posterior: singular Hessian, no Laplace errors')

        self.rms = float(np.sqrt(np.mean(self.compute_residuals()**2)))
        self.log_likelihood = self.compute_log_likelihood(theta)
        n_parameters = self.n_terms + 1
        self.bic = -2*self.log_likelihood + n_parameters*np.log(len(self.df))
        self.aic = -2*self.log_likelihood + 2*n_parameters

        return self

    def run_mcmc(self, n_walkers=32, n_steps=1500, burnin=500, seed=0, progress=False):

        '''
        Samples the posterior of the marginal likelihood with emcee

        The walkers start in a small ball around the maximum posterior
        (fit_maximum_posterior is run first if the current fit is not
        one), scaled by a tenth of the least squares errors. The sampler
        is kept whole; burn-in and the log-probability cutoff are applied
        whenever the chain is read (get_mcmc_chain), so they can be
        changed afterwards. The coefficients, their errors and sigma_int
        are set from the chain at the end.

        Parameters
        ----------
        n_walkers, n_steps: int
        burnin: int
            Steps discarded when the chain is read. Stored as self.burnin
        seed: int
        progress: bool
            Show the emcee progress bar

        Returns
        ----------
        self
        '''

        import emcee

        if self.node_design is None:
            raise ValueError('run setup_likelihood first')
        if self.fit_method != 'maximum_posterior':
            self.fit_maximum_posterior()

        start = np.append(self.coefficients, np.log(self.sigma_int))
        n_dim = len(start)

        #walker ball: a tenth of the least squares errors around the start,
        #and a tenth in ln sigma_int
        least_squares = EmpiricalRelation(self.df, self.terms, self.pivots, y=self.y).fit_least_squares()
        scale = np.append(least_squares.coefficient_errors, 0.1)
        rng = np.random.default_rng(seed)
        initial = start + 0.1*scale*rng.standard_normal((n_walkers, n_dim))

        self.sampler = emcee.EnsembleSampler(n_walkers, n_dim, self.compute_log_posterior)
        self.sampler.run_mcmc(initial, n_steps, progress=progress)

        #a chain run here replaces any loaded one
        if hasattr(self, '_mcmc_chain_path'):
            del self._mcmc_chain_path

        self.burnin = burnin
        self.get_mcmc_chain()

        return self

    def get_mcmc_chain(self):

        '''
        The flattened posterior samples after burn-in and the
        log-probability cutoff, from the live sampler or a loaded chain

        Also sets the fit from the chain: coefficients are the posterior
        medians, coefficient errors the half width of the 16 to 84 per
        cent interval, covariance the sample covariance, sigma_int the
        median, and rms, log_likelihood, bic and aic follow. Change
        self.burnin or self.lnprob_cutoff and call again to re-read.

        Returns
        ----------
        samples: pandas.DataFrame
            One column per term plus sigma_int, one row per kept sample.
            Also stored as self.posterior_samples
        lnprob: array
            Log posterior of each kept sample
        '''

        if hasattr(self, '_mcmc_chain_path'):
            chain = self.loaded_chain
            lnprob = self.loaded_lnprob
        elif self.sampler is not None:
            chain = self.sampler.get_chain(discard=0, thin=1)          #(n_steps, n_walkers, n_dim)
            lnprob = self.sampler.lnprobability.copy()                 #(n_walkers, n_steps)
        else:
            raise ValueError('no chain: run_mcmc or load_mcmc_chain first')

        chain = chain[self.burnin:, :, :]
        lnprob = lnprob[:, self.burnin:].T                             #(n_steps, n_walkers)

        chain_flat = chain.reshape(-1, chain.shape[2])
        lnprob_flat = lnprob.reshape(-1)

        keep = lnprob_flat > self.lnprob_cutoff
        chain_flat = chain_flat[keep]
        lnprob_flat = lnprob_flat[keep]

        samples = pd.DataFrame(chain_flat[:, :-1], columns=self.terms)
        samples['sigma_int'] = np.exp(chain_flat[:, -1])
        self.posterior_samples = samples

        lower, median, upper = np.percentile(chain_flat, [16, 50, 84], axis=0)
        self.coefficients = median[:-1].copy()
        self.coefficient_errors = 0.5*(upper - lower)[:-1]
        self.covariance = np.cov(chain_flat[:, :-1], rowvar=False)
        self.sigma_int = float(np.exp(median[-1]))
        self.fit_method = 'mcmc'

        self.rms = float(np.sqrt(np.mean(self.compute_residuals()**2)))
        if self.node_design is not None:
            self.log_likelihood = self.compute_log_likelihood(median)
            n_parameters = self.n_terms + 1
            self.bic = -2*self.log_likelihood + n_parameters*np.log(len(self.df))
            self.aic = -2*self.log_likelihood + 2*n_parameters

        return samples, lnprob_flat

    def save_mcmc_chain(self, outfile, full=True):

        '''
        Pickles the chain and log probabilities

        Parameters
        ----------
        outfile: str
        full: bool
            Save the whole chain, (n_steps, n_walkers, n_dim), and the log
            probabilities, (n_walkers, n_steps), so burn-in can be chosen
            on loading. False saves only the flattened samples frame and
            their log probabilities, as returned by get_mcmc_chain
        '''

        if hasattr(self, '_mcmc_chain_path'):
            chain, lnprob = self.loaded_chain, self.loaded_lnprob
        elif self.sampler is not None:
            chain = self.sampler.get_chain(discard=0, thin=1)
            lnprob = self.sampler.lnprobability.copy()
        else:
            raise ValueError('no chain to save')

        if not full:
            chain, lnprob = self.get_mcmc_chain()

        with open(outfile, 'wb') as p:
            pickle.dump((chain, lnprob), p)

    def load_mcmc_chain(self, infile, burnin=None):

        '''
        Loads a full chain saved by save_mcmc_chain and sets the fit from
        it, so the sampler does not have to be re-run

        Parameters
        ----------
        infile: str
        burnin: int
            Steps to discard. Defaults to the current self.burnin

        Returns
        ----------
        self
        '''

        with open(infile, 'rb') as p:
            chain, lnprob = pickle.load(p)

        if chain.ndim != 3:
            raise ValueError('load_mcmc_chain needs a chain saved with full=True')
        if chain.shape[2] != self.n_terms + 1:
            raise ValueError(f'chain has {chain.shape[2]} parameters, this relation has {self.n_terms + 1}')

        self.loaded_chain = chain
        self.loaded_lnprob = lnprob
        self._mcmc_chain_path = infile
        if burnin is not None:
            self.burnin = burnin

        self.get_mcmc_chain()

        return self
    def check_mcmc_convergence(self, verbose=True):

        '''
        Convergence diagnostics of the chain after burn-in, one row per
        parameter

        R-hat compares the spread of the walker means with the spread
        within walkers (Gelman-Rubin across walkers); values near 1 mean the
        walkers have mixed, above about 1.05 they have not. The integrated
        autocorrelation time tau is how many steps apart samples are
        effectively independent (emcee's estimator); emcee's rule of thumb
        is a chain at least 50 tau long, and the estimate itself is only
        trustworthy when that holds. The effective sample size is the
        number of kept samples divided by tau. The acceptance fraction
        (live sampler only) should sit between about 0.2 and 0.5.

        Samples below lnprob_cutoff are left out, as get_mcmc_chain does.

        Parameters
        ----------
        verbose: bool
            Print a one-line summary and any warnings

        Returns
        ----------
        diagnostics: pandas.DataFrame
            Columns parameter, rhat, tau, n_steps / tau, effective samples
        '''

        import emcee

        if hasattr(self, '_mcmc_chain_path'):
            chain = self.loaded_chain
            lnprob = self.loaded_lnprob
            acceptance = None
        elif self.sampler is not None:
            chain = self.sampler.get_chain(discard=0, thin=1)
            lnprob = self.sampler.lnprobability
            acceptance = float(np.mean(self.sampler.acceptance_fraction))
        else:
            raise ValueError('no chain: run_mcmc or load_mcmc_chain first')

        chain = chain[self.burnin:, :, :].copy()                #(n_steps, n_walkers, n_dim)
        chain[:, :, -1] = np.exp(chain[:, :, -1])               #sigma_int rather than ln sigma_int
        lnprob = lnprob[:, self.burnin:].T                     #(n_steps, n_walkers)
        chain[lnprob <= self.lnprob_cutoff] = np.nan
        n_steps, n_walkers, n_dim = chain.shape

        #integrated autocorrelation time per parameter, from the walkers
        #that survive the cutoff entirely. tol=0 returns the estimate even
        #when the chain is shorter than 50 tau, rather than raising
        complete_walkers = ~np.isnan(chain).any(axis=(0, 2))
        tau = emcee.autocorr.integrated_time(chain[:, complete_walkers, :], tol=0)

        rows = []
        for k, name in enumerate(self.terms + ['sigma_int']):

            values = chain[:, :, k]                              #(n_steps, n_walkers)

            #R-hat: within-walker variance W, between-walker variance B of
            #the walker means, pooled variance, ratio
            within = np.nanmean(np.nanvar(values, axis=0, ddof=1))
            walker_means = np.nanmean(values, axis=0)
            n_valid = np.sum(~np.isnan(walker_means))
            between = n_steps / (n_valid - 1) * np.nansum((walker_means - np.nanmean(walker_means))**2)
            pooled = (n_steps - 1)/n_steps * within + between/n_steps
            rhat = float(np.sqrt(pooled/within))

            rows.append({'parameter': name, 'rhat': rhat, 'tau': float(tau[k]),
                         'n_steps / tau': n_steps/float(tau[k]),
                         'effective samples': int(np.sum(~np.isnan(values)) / tau[k])})

        diagnostics = pd.DataFrame(rows)

        if verbose:
            worst = diagnostics.iloc[diagnostics.rhat.argmax()]
            longest = diagnostics.iloc[diagnostics.tau.argmax()]
            print(f'{n_steps} steps after burn-in, {n_walkers} walkers'
                  + (f', acceptance {acceptance:.2f}' if acceptance is not None else ''))
            print(f'largest R-hat {worst.rhat:.3f} ({worst.parameter}); longest tau {longest.tau:.0f} steps '
                  f'({longest.parameter}), chain is {longest["n_steps / tau"]:.0f} tau long; '
                  f'fewest effective samples {diagnostics["effective samples"].min()}')
            if diagnostics.rhat.max() > 1.05:
                print('warning: R-hat above 1.05, the walkers have not mixed; run longer or check the trace')
            if diagnostics['n_steps / tau'].min() < 50:
                print('warning: chain shorter than 50 tau, the tau estimate is itself uncertain; run longer')
            if acceptance is not None and not (0.2 < acceptance < 0.5):
                print('warning: acceptance fraction outside 0.2 to 0.5')

        return diagnostics

    def __repr__(self):

        n = 'no sample' if self.df is None else f'N={len(self.df)}'
        if self.coefficients is None:
            state = 'unfit'
        elif self.sigma_int is None:
            state = 'given coefficients'
        else:
            state = f'{self.fit_method}: rms={self.rms:.4f} sigma_int={self.sigma_int:.4f}'
            #a chain loaded without setup_likelihood has no likelihood to give a BIC
            if self.bic is not None:
                state += f' BIC={self.bic:.1f}'

        #the prior is part of the marginal likelihood, so a relation that
        #has one says which
        prior = ''
        if self.unmeasured_met_prior is not None:
            prior = (f', [M/H] prior N({self.unmeasured_met_prior[0]:+.2f}, {self.unmeasured_met_prior[1]:.2f}) '
                     f'{self.unmeasured_met_prior_source}, sigma_int prior scale {self.sigma_int_prior_scale:.3f}')

        return f'EmpiricalRelation({self.fit_quantity} = {"+".join(self.terms)}: {n}, {state}{prior})'
