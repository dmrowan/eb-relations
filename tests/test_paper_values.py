#!/usr/bin/env python

import numpy as np

from ebrelations import predict, relations

#Dom Rowan 2026

'''
The shipped relations against the values printed in the paper

    pytest tests/test_paper_values.py
'''

#the log R coefficients of the 8-term relations as printed, in the order
#1, X, Y, Z, X2, Y2, Z2, YZ, and the number of decimals each is printed to
paper_logg = [(0.1688, 4), (0.63, 2), (-0.593, 3), (0.066, 3), (0.19, 2), (0.047, 3), (0.007, 3), (-0.028, 3)]
paper_logrho = [(0.0182, 4), (0.386, 3), (-0.368, 3), (0.038, 3), (0.12, 2), (0.008, 3), (0.004, 3), (-0.011, 3)]


def test_coefficients():

    for y, paper in [('logg', paper_logg), ('logrho', paper_logrho)]:
        relation = relations[f'8-term {y}']
        assert relation['terms'] == ['1', 'X', 'Y', 'Z', 'X2', 'Y2', 'Z2', 'YZ']
        for coefficient, (value, decimals) in zip(relation['coefficients'], paper):
            assert abs(coefficient - value) <= 0.5*10**-decimals + 1e-9


def test_sigma_int():

    assert round(relations['8-term logg']['sigma_int'], 4) == 0.0085
    assert round(relations['14-term logg']['sigma_int'], 4) == 0.0077
    assert round(relations['8-term logrho']['sigma_int'], 4) == 0.0054
    assert round(relations['14-term logrho']['sigma_int'], 4) == 0.0050


def test_sun():

    #(R, M) of the Sun as printed for each relation
    paper = {('8-term', 'logg'): (1.014, 1.028), ('14-term', 'logg'): (1.013, 1.025),
             ('8-term', 'logrho'): (1.008, 1.024), ('14-term', 'logrho'): (1.007, 1.021)}

    for (model, y), (radius, mass) in paper.items():
        if y == 'logg':
            sun = predict(5772, 0.0, logg=4.438, model=model)
        else:
            sun = predict(5772, 0.0, logrho=0.0, model=model)
        assert abs(sun.R[0] - radius) < 0.001
        assert abs(sun.M[0] - mass) < 0.001
        assert sun.in_range[0]


def test_arrays_and_errors():

    result = predict([5000, 6500, 9000], [0.0, -0.5, 0.1], logg=[4.5, 4.2, 4.0],
                     teff_err=100, mh_err=0.1, logg_err=0.05)
    no_errors = predict([5000, 6500, 9000], [0.0, -0.5, 0.1], logg=[4.5, 4.2, 4.0])
    assert len(result) == 3
    assert np.all(result.logR_err > no_errors.logR_err)
    #with no input errors the radius error is at least the intrinsic scatter
    assert np.all(no_errors.logR_err >= relations['8-term logg']['sigma_int'])
