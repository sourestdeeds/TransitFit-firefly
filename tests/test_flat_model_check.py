"""The flat-model check of the likelihood is np.isclose(model, 1, atol=0, rtol=1e-7).all() written out, and must answer as it did."""
import inspect
import re

import numpy as np

from transitfit import _likelihood


def test_the_written_out_check_answers_as_isclose_did():
    source = inspect.getsource(_likelihood.LikelihoodCalculator.find_likelihood)
    expression = re.search(r'if (np\.all\(np\.abs\(model_flux - 1\) <= 1\.e-7\)):', source).group(1)
    ones = np.ones(50)
    cases = [ones, ones - 1e-2, ones - 2e-7, ones - 1e-7, ones - 0.5e-7, ones + 1e-7, ones + 2e-7, ones * np.nan, ones * np.inf,
             np.r_[ones, 0.99], np.r_[ones, np.nan], np.r_[ones, -np.inf], np.array([]),
             *(1 + np.random.default_rng(1).normal(0, 1e-7, (200, 3)))]
    for model_flux in cases:
        assert eval(expression, {'np': np, 'model_flux': model_flux}) == np.isclose(model_flux, 1, atol=0., rtol=1.e-7).all(), model_flux
