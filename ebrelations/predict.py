#!/usr/bin/env python

import json
import numpy as np
import os
import pandas as pd

from .core import design_matrix, logg_sun_constant

#Dom Rowan 2026

'''
Radii and masses from the published relations

The four relations of the paper: the 8-term and 14-term polynomials, each
with Y = log g and with Y = log rho (mean density in solar units). The
coefficients are the posterior medians at full precision; the tables in the
paper round them.
'''

data_dir = os.path.join(os.path.dirname(__file__), 'data')

with open(os.path.join(data_dir, 'relations.json')) as f:
    relations = json.load(f)

#1000 thinned posterior draws per relation: one column per term, then sigma_int
posterior_draws = dict(np.load(os.path.join(data_dir, 'posterior_draws.npz')))


def predict(teff, mh, logg=None, logrho=None, model='8-term',
            teff_err=0.0, mh_err=0.0, logg_err=0.0, logrho_err=0.0):

    '''
    log R and log M from Teff, [M/H] and either log g or log rho

    The mass follows from the radius: log M = 2 log R + log g - 4.438, or
    log M = 3 log R + log rho.

    The errors add three pieces in quadrature: the input errors through
    the relation (central differences), the spread of the prediction over
    the posterior draws of the coefficients, and the intrinsic scatter of
    the relation.

    Parameters
    ----------
    teff: float or array
        Effective temperature in K
    mh: float or array
        [M/H]
    logg: float or array
        log surface gravity in cgs. Give this or logrho
    logrho: float or array
        log10 of the mean density in solar units
    model: str
        '8-term' or '14-term'
    teff_err, mh_err, logg_err, logrho_err: float or array
        1 sigma errors on the inputs

    Returns
    ----------
    result: pandas.DataFrame
        One row per star: logR, logR_err, logM, logM_err, R, R_err, M,
        M_err in solar units, and in_range, False where the inputs are
        outside the box the calibration sample spans
    '''

    if (logg is None) == (logrho is None):
        raise ValueError('give one of logg or logrho')

    y = 'logg' if logrho is None else 'logrho'
    relation = relations[f'{model} {y}']
    terms, pivots = relation['terms'], relation['pivots']
    coefficients = np.array(relation['coefficients'])
    draws = posterior_draws[f'{model} {y}'][:, :-1]

    #log M = k log R + Y + constant
    k = 2 if y == 'logg' else 3
    constant = -logg_sun_constant if y == 'logg' else 0.0

    teff, Y, mh = np.broadcast_arrays(np.atleast_1d(teff).astype(float),
                                      logg if logrho is None else logrho, mh)
    inputs = [np.log10(teff), Y.astype(float), mh.astype(float)]
    input_errors = [teff_err/(teff*np.log(10)), logg_err if logrho is None else logrho_err, mh_err]

    A = design_matrix(terms, *inputs, pivots)
    logR = np.dot(A, coefficients)
    logM = k*logR + inputs[1] + constant

    #the input errors through the relation, by central differences. The mass
    #depends on Y both through the radius and directly
    step = 1e-4
    var_R, var_M = 0.0, 0.0
    for i, error in enumerate(input_errors):
        up = [x + step*(j == i) for j, x in enumerate(inputs)]
        down = [x - step*(j == i) for j, x in enumerate(inputs)]
        gradient = np.dot(design_matrix(terms, *up, pivots) - design_matrix(terms, *down, pivots), coefficients)/(2*step)
        var_R = var_R + (gradient*error)**2
        var_M = var_M + ((k*gradient + (i == 1))*error)**2

    #the spread over the coefficient posterior, and the intrinsic scatter
    var_relation = np.dot(A, draws.T).std(axis=1)**2 + relation['sigma_int']**2
    logR_err = np.sqrt(var_R + var_relation)
    logM_err = np.sqrt(var_M + k**2*var_relation)

    limits = relation['range']
    in_range = ((teff >= limits['teff'][0]) & (teff <= limits['teff'][1])
                & (inputs[1] >= limits[y][0]) & (inputs[1] <= limits[y][1])
                & (inputs[2] >= limits['met'][0]) & (inputs[2] <= limits['met'][1]))

    return pd.DataFrame({'logR': logR, 'logR_err': logR_err, 'logM': logM, 'logM_err': logM_err,
                         'R': 10**logR, 'R_err': np.log(10)*10**logR*logR_err,
                         'M': 10**logM, 'M_err': np.log(10)*10**logM*logM_err,
                         'in_range': in_range})
