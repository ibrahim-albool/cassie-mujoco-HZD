import numpy as np
from scipy.special import comb


class TrajectoryUtils:
    def __init__(self, cassie_env):
        self.env = cassie_env
        self.sfast_b = np.ones((1, 22))
        self.sfast_b[0, :2] = 0.
        self.sslow_b = np.ones((1, 6))
        self.sslow_b[0, :2] = 0.

    def calc_s_curves(self, s):
        env = self.env
        env.fast_s = self.bezier(self.sfast_b, s)
        env.dfast_s = self.dbezier(self.sfast_b, s)
        env.slow_s = self.dbezier(self.sslow_b, s)
        env.dslow_s = self.dbezier(self.sslow_b, s)

    def dbezier(self, coeff, s):
        dcoeff = self.diff_coeff(coeff)
        return self.bezier(dcoeff, s)

    def bezier(self, coeff, s):  # accepts S in row or column and returns an array of the same orientation
        (n, m) = coeff.shape
        (x, y) = s.shape
        m = m - 1  # Bezier polynomials have m terms for m-1 order
        fcn = np.zeros((n, y))
        for k in range(m):
            fcn = fcn + coeff[:, k + 1] * self.singleterm_bezier(m, k + 1, s)
        return fcn

    def singleterm_bezier(self, m, k, s):
        if k == 0:
            return comb(m, k, exact=False) * np.power(1 - s, m - k)
        elif m == k:
            return comb(m, k, exact=False) * np.power(s, k)
        else:
            return comb(m, k, exact=False) * np.power(s, k) * np.power(1 - s, m - k)

    def diff_coeff(self, coeff):
        M = coeff.shape[1] - 1
        A = np.zeros((M, M + 1))
        print(M)
        print(A.shape)
        for i in np.arange(-1, M - 1):
            A[i + 1, i + 1] = -(M - i) * comb(M, i, exact=False) / (comb(M - 1, i, exact=False) + np.finfo(float).eps)
            A[i + 1, i + 2] = (i + 1) * comb(M, i + 1, exact=False) / (
                    comb(M - 1, i, exact=False) + np.finfo(float).eps)
        A[M - 1, M] = M * comb(M, M, exact=False)
        return np.dot(coeff, np.transpose(A))

    def dbezier(self, coeff, s):
        dcoeff = self.diff_coeff(coeff)
        return self.bezier(dcoeff, s)
