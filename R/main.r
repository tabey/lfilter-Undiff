# main.R
# R port of Python main.py
# Polynomial differencing coefficients and recursive undifferencing

diff_poly <- function(d, D, s) {
  # Coefficients of (1-L)^d (1-L^s)^D, i.e. [delta_0, delta_1, ..., delta_K]
  # (1-L)^d  ->  [C(d,0), -C(d,1), ..., (-1)^d C(d,d)]
  if (d > 0) {
    reg <- sapply(0:d, function(i) choose(d, i) * (-1)^i)
  } else {
    reg <- 1
  }

  # (1-L^s)^D  ->  sparse: delta_{j*s} = (-1)^j C(D,j), else 0
  seas <- numeric(D * s + 1)
  for (j in 0:D) {
    seas[j * s + 1] <- choose(D, j) * (-1)^j  # +1 for 1-based indexing
  }

  # Convolve the two polynomials (manual = polynomial multiplication)
  la <- length(reg)
  lb <- length(seas)
  delta <- numeric(la + lb - 1)
  for (i in 1:la) {
    for (j in 1:lb) {
      delta[i + j - 1] <- delta[i + j - 1] + reg[i] * seas[j]
    }
  }
  return(delta)
}

undifference <- function(w, y_hist, d, D, s) {
  # Undifference forecasted differenced values
  # w       : forecasted differenced values, length h
  # y_hist  : historical original series, length T (T >= d + D*s)
  # d, D, s : regular diff order, seasonal diff order, seasonal period
  # Returns : undifferenced forecasts, length h

  delta <- diff_poly(d, D, s)
  K <- length(delta) - 1

  if (K == 0) {
    return(as.numeric(w))
  }

  h <- length(w)
  # Last K values of historical series (chronological order)
  y_past <- tail(as.numeric(y_hist), K)

  # Build full y sequence: [past values, future values to be computed]
  y_full <- c(y_past, rep(NA_real_, h))

  # Recursive undifferencing: y[n] = w[n] - sum_{k=1}^{K} delta[k+1] * y[n-k]
  for (n in 1:h) {
    idx <- K + n
    val <- w[n]
    for (k in 1:K) {
      val <- val - delta[k + 1] * y_full[idx - k]
    }
    y_full[idx] <- val
  }

  # Return only the forecasted (undifferenced) portion
  return(y_full[(K + 1):(K + h)])
}