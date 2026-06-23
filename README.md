# SARIMA Undifferencing

Polynomial differencing coefficients and recursive undifferencing for
SARIMA forecasts. Useful when you fit a model on pre-differenced data
and need to map forecasts back to the original scale.

Two language ports are provided:

- **Python** (`main.py`) — uses `scipy.signal.lfilter` for the inverse filter.
- **R** (`main.r`) — uses a direct recursive loop, no external signal-processing package required.

## How it works

The pipeline has two stages: **differencing** (before fitting) and
**undifferencing** (after forecasting).

```mermaid
flowchart LR
    A["y_hist<br/>(original series)"] --> B["Apply δ(L)"]
    B --> C["w<br/>(differenced series)"]
    C --> D["Fit SARIMA<br/>d=0, D=0"]
    D --> E["w_fc<br/>(differenced forecasts)"]
    A --> F["Last K values<br/>of y_hist"]
    E --> G["Recursive<br/>undifferencing"]
    F --> G
    G --> H["y_fc<br/>(original-scale forecasts)"]
```

### The recursion window

At each forecast step $t$, the undifferenced value $y_t$ depends on the
forecasted difference $w_t$ and the previous $K = d + D s$ values of $y$
(some historical, some already computed).

| Step | Forecast $w$ | Look-back buffer ($K$ most recent $y$) | Computed $y$ |
|------|--------------|----------------------------------------|--------------|
| $t$ | $w_t$ | $[y_{t-1},\; y_{t-2},\; \dots,\; y_{t-K}]$ | $y_t = w_t - \sum_{k=1}^{K} \delta_k \, y_{t-k}$ |
| $t+1$ | $w_{t+1}$ | $[y_t,\; y_{t-1},\; \dots,\; y_{t-K+1}]$ | $y_{t+1} = w_{t+1} - \sum_{k=1}^{K} \delta_k \, y_{t+1-k}$ |
| $t+2$ | $w_{t+2}$ | $[y_{t+1},\; y_t,\; \dots,\; y_{t-K+2}]$ | $y_{t+2} = w_{t+2} - \sum_{k=1}^{K} \delta_k \, y_{t+2-k}$ |

As the window slides forward, each newly computed $y$ enters the buffer
and the oldest value drops out.

### Why this works

The differencing polynomial is invertible by construction
($\delta(L) = (1-L)^d (1-L^s)^D$ has all roots on the unit circle), so
the recursion is stable: errors in early forecast steps don't blow up
exponentially in later steps.

## Installation

### Python

```bash
pip install numpy scipy pmdarima statsmodels matplotlib
```

### R

```r
install.packages("forecast")
```

## Usage

### Python

```python
import numpy as np
from main import *

delta = diff_poly(d=1, D=1, s=12)
w = np.convolve(y, delta, mode="valid")
y_recovered = undifference_lfilter(w, y[:len(delta)-1], d=1, D=1, s=12)
```

See `example.ipynb` for a full end-to-end run on the Air Passengers
dataset, including a side-by-side comparison with `statsmodels.SARIMAX`.

### R

```r
source("main.r")

delta <- diff_poly(d = 1, D = 1, s = 12)
w <- stats::filter(y, delta, sides = 1)
w <- w[!is.na(w)]
y_recovered <- undifference(w, y[1:(length(delta) - 1)],
                            d = 1, D = 1, s = 12)
```

See `R/example.ipynb` for the full Air Passengers comparison using
`forecast::Arima`.

## Notes on the R port

- `forecast::Arima` (wrapping `stats::arima`) automatically drops the
  intercept when $d > 0$ but includes one when $d = 0$. If you compare
  an original-scale fit against a pre-differenced fit, explicitly set
  `include.mean = FALSE` on the differenced model so the two are
  symmetric:

  ```r
  model_diff <- Arima(ts(w_train, frequency = 12),
                      order = c(1, 0, 1),
                      seasonal = c(0, 0, 1),
                      method = "ML",
                      include.mean = FALSE)
  ```

- Estimation defaults also differ between `stats::arima` (CSS-ML) and
  `statsmodels.SARIMAX` (exact ML via Kalman filter). Use `method = "ML"`
  in R if you want closer parity with Python.

## Validation

Both ports round-trip exactly: applying `diff_poly` to a series and then
`undifference` (or `undifference_lfilter`) recovers the original series
up to floating-point tolerance.
