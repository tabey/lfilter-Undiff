import numpy as np
from scipy.signal import lfilter
from scipy.special import comb

def diff_poly(d, D, s):
    """Coefficients of (1-L)^d (1-L^s)^D, i.e. [δ_0, δ_1, ..., δ_K]."""
    # (1-L)^d  ->  [C(d,0), -C(d,1), ..., (-1)^d C(d,d)]
    reg = np.array([comb(d, i, exact=True) * (-1)**i for i in range(d + 1)],
                   dtype=float)
    # (1-L^s)^D  ->  sparse: δ_{js} = (-1)^j C(D,j), else 0
    seas = np.zeros(D * s + 1, dtype=float)
    for j in range(D + 1):
        seas[j * s] = comb(D, j, exact=True) * (-1)**j
    # Convolve the two polynomials
    return np.convolve(reg, seas)

def undifference_lfilter(w, y_hist, d, D, s):
    """
    w       : forecasted differenced values, shape (h,)
    y_hist  : historical original series, shape (T,)  with T >= d + D*s
    d, D, s : regular diff order, seasonal diff order, seasonal period
    Returns : undifferenced forecasts, shape (h,)
    """
    delta = diff_poly(d, D, s)
    K = len(delta) - 1

    if K == 0:
        return w.astype(float).copy()

    # lfilter solves:  a[0] y[n] + a[1] y[n-1] + ... = b[0] x[n]
    # Our equation:    y[n] + δ_1 y[n-1] + ... + δ_K y[n-K] = w[n]
    b = np.array([1.0])
    a = delta                                    # [1, δ_1, ..., δ_K]

    # Past K values, most-recent-first: [y_T, y_{T-1}, ..., y_{T-K+1}]
    y_past = y_hist[-K:][::-1].astype(float)

    # Initial state:  z_i = -dot(delta[i+1:], y_past[:K-i])
    zi = np.zeros(K)
    for i in range(K):
        n = K - i
        zi[i] = -np.dot(delta[i + 1:], y_past[:n])

    y_forecast, _ = lfilter(b, a, w.astype(float), zi=zi)
    return y_forecast