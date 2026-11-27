"""Single-market indicators, ported from COMP_VAR.CPP.

Each numba kernel follows its C++ branch statement by statement (including the
order of floating-point operations) and writes into `out`.  It returns
front_bad, the number of undefined values at the start of the series.
`comp_var()` is the dispatcher that mirrors the C++ function of the same name.
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from . import _fti
from ._inform import entropy as _entropy, mut_inf as _mut_inf
from ._numerics import F_CDF, atr, igamma, legendre_3, normal_cdf, variance

# Variable codes from CONST.H (kept for reference and for the dispatcher)
VAR_RSI = 10
VAR_DETRENDED_RSI = 12
VAR_STOCHASTIC_RSI = 14
VAR_STOCHASTIC = 16
VAR_MA_DIFF = 18
VAR_MACD = 20
VAR_PPO = 22
VAR_LINEAR_TREND = 24
VAR_QUADRATIC_TREND = 26
VAR_CUBIC_TREND = 28
VAR_PRICE_INTENSITY = 30
VAR_ADX = 34
VAR_AROON_UP = 36
VAR_AROON_DOWN = 38
VAR_AROON_DIFF = 40
VAR_CLOSE_MINUS_MA = 50
VAR_LINEAR_DEVIATION = 52
VAR_QUADRATIC_DEVIATION = 54
VAR_CUBIC_DEVIATION = 56
VAR_PRICE_CHANGE_OSCILLATOR = 60
VAR_PRICE_VARIANCE_RATIO = 62
VAR_CHANGE_VARIANCE_RATIO = 64
VAR_INTRADAY_INTENSITY = 70
VAR_MONEY_FLOW = 72
VAR_REACTIVITY = 74
VAR_PRICE_VOLUME_FIT = 76
VAR_VOLUME_WEIGHTED_MA_RATIO = 78
VAR_NORMALIZED_ON_BALANCE_VOLUME = 80
VAR_DELTA_ON_BALANCE_VOLUME = 82
VAR_NORMALIZED_POSITIVE_VOLUME_INDEX = 84
VAR_NORMALIZED_NEGATIVE_VOLUME_INDEX = 86
VAR_VOLUME_MOMENTUM = 88
VAR_ENTROPY = 100
VAR_MUTUAL_INFORMATION = 102
VAR_FTI_LOWPASS = 110
VAR_FTI_BEST_PERIOD = 112
VAR_FTI_BEST_FTI = 114
VAR_FTI_BEST_WIDTH = 116

ERROR_OK = 0
ERROR_FTI = 5


def _ip(p):
    """C idiom (int) (param + 0.5)."""
    return int(p + 0.5)


# ---------------------------------------------------------------------------
#  RSI family
# ---------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def _rsi_into(close, lookback, work):
    """Wilder RSI as in COMP_VAR (seeded with a simple average) into work[lookback:]."""
    n = close.shape[0]
    upsum = 1.e-60
    dnsum = 1.e-60
    for icase in range(1, lookback):
        diff = close[icase] - close[icase - 1]
        if diff > 0.0:
            upsum += diff
        else:
            dnsum -= diff
    upsum /= (lookback - 1)
    dnsum /= (lookback - 1)
    for icase in range(lookback, n):
        diff = close[icase] - close[icase - 1]
        if diff > 0.0:
            upsum = ((lookback - 1) * upsum + diff) / lookback
            dnsum *= (lookback - 1.0) / lookback
        else:
            dnsum = ((lookback - 1) * dnsum - diff) / lookback
            upsum *= (lookback - 1.0) / lookback
        work[icase] = 100.0 * upsum / (upsum + dnsum)


@njit(cache=True, error_model="numpy")
def k_rsi(close, lookback, out):
    front_bad = lookback
    for icase in range(min(front_bad, out.shape[0])):
        out[icase] = 50.0
    _rsi_into(close, lookback, out)
    return front_bad


@njit(cache=True, error_model="numpy")
def k_detrended_rsi(close, short_length, long_length, length, out):
    n = close.shape[0]
    front_bad = long_length + length - 1
    work1 = np.zeros(n)
    work2 = np.zeros(n)

    # Short (detrended) RSI.  The C++ uses (short_length - 1.0) here, a double,
    # where plain RSI uses the int (lookback - 1); the value is identical.
    upsum = 1.e-60
    dnsum = 1.e-60
    for icase in range(1, short_length):
        diff = close[icase] - close[icase - 1]
        if diff > 0.0:
            upsum += diff
        else:
            dnsum -= diff
    upsum /= (short_length - 1)
    dnsum /= (short_length - 1)
    for icase in range(short_length, n):
        diff = close[icase] - close[icase - 1]
        if diff > 0.0:
            upsum = ((short_length - 1.0) * upsum + diff) / short_length
            dnsum *= (short_length - 1.0) / short_length
        else:
            dnsum = ((short_length - 1.0) * dnsum - diff) / short_length
            upsum *= (short_length - 1.0) / short_length
        work1[icase] = 100.0 * upsum / (upsum + dnsum)
        if short_length == 2:
            work1[icase] = -10.0 * math.log(2.0 / (1 + 0.00999 * (2 * work1[icase] - 100)) - 1)

    # Long (detrender) RSI
    upsum = 1.e-60
    dnsum = 1.e-60
    for icase in range(1, long_length):
        diff = close[icase] - close[icase - 1]
        if diff > 0.0:
            upsum += diff
        else:
            dnsum -= diff
    upsum /= (long_length - 1)
    dnsum /= (long_length - 1)
    for icase in range(long_length, n):
        diff = close[icase] - close[icase - 1]
        if diff > 0.0:
            upsum = ((long_length - 1.0) * upsum + diff) / long_length
            dnsum *= (long_length - 1.0) / long_length
        else:
            dnsum = ((long_length - 1.0) * dnsum - diff) / long_length
            upsum *= (long_length - 1.0) / long_length
        work2[icase] = 100.0 * upsum / (upsum + dnsum)

    for icase in range(min(front_bad, n)):
        out[icase] = 0.0

    for icase in range(front_bad, n):
        xmean = 0.0
        ymean = 0.0
        for i in range(length):
            k = icase - i
            xmean += work2[k]
            ymean += work1[k]
        xmean /= length
        ymean /= length
        xss = 0.0
        xy = 0.0
        for i in range(length):
            k = icase - i
            xdiff = work2[k] - xmean
            ydiff = work1[k] - ymean
            xss += xdiff * xdiff
            xy += xdiff * ydiff
        coef = xy / (xss + 1.e-60)
        xdiff = work2[icase] - xmean
        ydiff = work1[icase] - ymean
        out[icase] = ydiff - coef * xdiff
    return front_bad


@njit(cache=True, error_model="numpy")
def k_stochastic(high, low, close, lookback, n_to_smooth, out):
    n = close.shape[0]
    front_bad = lookback - 1
    for icase in range(min(front_bad, n)):
        out[icase] = 50.0
    sto_1 = 0.0
    sto_2 = 0.0
    for icase in range(front_bad, n):
        min_val = 1.e60
        max_val = -1.e60
        for j in range(lookback):
            if high[icase - j] > max_val:
                max_val = high[icase - j]
            if low[icase - j] < min_val:
                min_val = low[icase - j]
        sto_0 = (close[icase] - min_val) / (max_val - min_val + 1.e-60)
        if n_to_smooth == 0:
            out[icase] = 100.0 * sto_0
        else:
            if icase == front_bad:
                sto_1 = sto_0
                out[icase] = 100.0 * sto_0
            else:
                sto_1 = 0.33333333 * sto_0 + 0.66666667 * sto_1
                if n_to_smooth == 1:
                    out[icase] = 100.0 * sto_1
                else:
                    if icase == front_bad + 1:
                        sto_2 = sto_1
                        out[icase] = 100.0 * sto_1
                    else:
                        sto_2 = 0.33333333 * sto_1 + 0.66666667 * sto_2
                        out[icase] = 100.0 * sto_2
    return front_bad


@njit(cache=True, error_model="numpy")
def k_stochastic_rsi(close, lookback, lookback2, n_to_smooth, out):
    n = close.shape[0]
    front_bad = lookback + lookback2 - 1
    for icase in range(min(front_bad, n)):
        out[icase] = 50.0
    work1 = np.zeros(n)
    _rsi_into(close, lookback, work1)
    for icase in range(front_bad, n):
        min_val = 1.e60
        max_val = -1.e60
        for j in range(lookback2):
            if work1[icase - j] > max_val:
                max_val = work1[icase - j]
            if work1[icase - j] < min_val:
                min_val = work1[icase - j]
        out[icase] = 100.0 * (work1[icase] - min_val) / (max_val - min_val + 1.e-60)
    if n_to_smooth > 1 and front_bad < n:
        alpha = 2.0 / (n_to_smooth + 1.0)
        smoothed = out[front_bad]
        for icase in range(front_bad + 1, n):
            smoothed = alpha * out[icase] + (1.0 - alpha) * smoothed
            out[icase] = smoothed
    return front_bad


# ---------------------------------------------------------------------------
#  Moving-average oscillators
# ---------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def k_ma_diff(high, low, close, short_length, long_length, lag, out):
    n = close.shape[0]
    front_bad = long_length + lag
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad, n):
        long_sum = 0.0
        short_sum = 0.0
        for k in range(icase - long_length + 1, icase + 1):
            long_sum += close[k - lag]
        long_sum /= long_length
        for k in range(icase - short_length + 1, icase + 1):
            short_sum += close[k]
        short_sum /= short_length
        diff = 0.5 * (long_length - 1.0) + lag
        diff -= 0.5 * (short_length - 1.0)
        denom = math.sqrt(abs(diff))
        denom *= atr(0, icase, long_length + lag, high, low, close)
        out[icase] = (short_sum - long_sum) / (denom + 1.e-60)
        out[icase] = 100.0 * normal_cdf(1.5 * out[icase]) - 50.0
    return front_bad


@njit(cache=True, error_model="numpy")
def k_macd(high, low, close, short_length, long_length, n_to_smooth, out):
    n = close.shape[0]
    front_bad = long_length + n_to_smooth
    if front_bad > n:
        front_bad = n
    long_alpha = 2.0 / (long_length + 1.0)
    short_alpha = 2.0 / (short_length + 1.0)
    long_sum = close[0]
    short_sum = close[0]
    out[0] = 0.0
    for icase in range(1, n):
        long_sum = long_alpha * close[icase] + (1.0 - long_alpha) * long_sum
        short_sum = short_alpha * close[icase] + (1.0 - short_alpha) * short_sum
        diff = 0.5 * (long_length - 1.0)
        diff -= 0.5 * (short_length - 1.0)
        denom = math.sqrt(abs(diff))
        k = long_length + n_to_smooth
        if k > icase:
            k = icase
        denom *= atr(0, icase, k, high, low, close)
        out[icase] = (short_sum - long_sum) / (denom + 1.e-15)
        out[icase] = 100.0 * normal_cdf(1.0 * out[icase]) - 50.0
    if n_to_smooth > 1:
        alpha = 2.0 / (n_to_smooth + 1.0)
        smoothed = out[0]
        for icase in range(1, n):
            smoothed = alpha * out[icase] + (1.0 - alpha) * smoothed
            out[icase] -= smoothed
    return front_bad


@njit(cache=True, error_model="numpy")
def k_ppo(close, short_length, long_length, n_to_smooth, out):
    n = close.shape[0]
    front_bad = long_length + n_to_smooth
    if front_bad > n:
        front_bad = n
    long_alpha = 2.0 / (long_length + 1.0)
    short_alpha = 2.0 / (short_length + 1.0)
    long_sum = close[0]
    short_sum = close[0]
    out[0] = 0.0
    for icase in range(1, n):
        long_sum = long_alpha * close[icase] + (1.0 - long_alpha) * long_sum
        short_sum = short_alpha * close[icase] + (1.0 - short_alpha) * short_sum
        out[icase] = 100.0 * (short_sum - long_sum) / (long_sum + 1.e-15)
        out[icase] = 100.0 * normal_cdf(0.2 * out[icase]) - 50.0
    if n_to_smooth > 1:
        alpha = 2.0 / (n_to_smooth + 1.0)
        smoothed = out[0]
        for icase in range(1, n):
            smoothed = alpha * out[icase] + (1.0 - alpha) * smoothed
            out[icase] -= smoothed
    return front_bad


# ---------------------------------------------------------------------------
#  Legendre trend and deviation
# ---------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def k_trend(high, low, close, lookback, atr_length, order, out):
    """order: 1 linear, 2 quadratic, 3 cubic."""
    n = close.shape[0]
    front_bad = (lookback - 1) if (lookback - 1) > atr_length else atr_length
    if front_bad > n:
        front_bad = n
    c1, c2, c3 = legendre_3(lookback)
    if order == 1:
        coefs = c1
    elif order == 2:
        coefs = c2
    else:
        coefs = c3
    for icase in range(front_bad):
        out[icase] = 0.0
    for icase in range(front_bad, n):
        dot_prod = 0.0
        mean = 0.0
        j = 0
        for k in range(icase - lookback + 1, icase + 1):
            price = math.log(close[k])
            mean += price
            dot_prod += price * coefs[j]
            j += 1
        mean /= lookback

        k = lookback - 1
        if lookback == 2:
            k = 2
        denom = atr(1, icase, atr_length, high, low, close) * k
        out[icase] = dot_prod * 2.0 / (denom + 1.e-60)

        yss = 0.0
        rsq = 0.0
        j = 0
        for k in range(icase - lookback + 1, icase + 1):
            price = math.log(close[k])
            diff = price - mean
            yss += diff * diff
            pred = dot_prod * coefs[j]
            j += 1
            diff = diff - pred
            rsq += diff * diff
        rsq = 1.0 - rsq / (yss + 1.e-60)
        if rsq < 0.0:
            rsq = 0.0
        out[icase] *= rsq
        out[icase] = 100.0 * normal_cdf(out[icase]) - 50.0
    return front_bad


@njit(cache=True, error_model="numpy")
def k_deviation(close, lookback, order, out):
    """order: 1 linear, 2 quadratic, 3 cubic.  lookback already minimum-adjusted."""
    n = close.shape[0]
    front_bad = lookback - 1
    if front_bad > n:
        front_bad = n
    w1, w2, w3 = legendre_3(lookback)
    for icase in range(front_bad):
        out[icase] = 0.0
    for icase in range(front_bad, n):
        c0 = 0.0
        c1 = 0.0
        c2 = 0.0
        c3 = 0.0
        j = 0
        for k in range(icase - lookback + 1, icase + 1):
            price = math.log(close[k])
            c0 += price
            c1 += price * w1[j]
            j += 1
        c0 /= lookback
        if order >= 2:
            j = 0
            for k in range(icase - lookback + 1, icase + 1):
                price = math.log(close[k])
                c2 += price * w2[j]
                j += 1
        if order == 3:
            j = 0
            for k in range(icase - lookback + 1, icase + 1):
                price = math.log(close[k])
                c3 += price * w3[j]
                j += 1

        j = 0
        s = 0.0
        for k in range(icase - lookback + 1, icase + 1):
            pred = c0 + c1 * w1[j]
            if order >= 2:
                pred += c2 * w2[j]
            if order == 3:
                pred += c3 * w3[j]
            diff = math.log(close[k]) - pred
            s += diff * diff
            j += 1

        denom = math.sqrt(s / lookback)
        if denom > 0.0:
            pred = c0 + c1 * w1[lookback - 1]
            if order >= 2:
                pred += c2 * w2[lookback - 1]
            if order == 3:
                pred += c3 * w3[lookback - 1]
            out[icase] = (math.log(close[icase]) - pred) / denom
            out[icase] = 100.0 * normal_cdf(0.6 * out[icase]) - 50.0
        else:
            out[icase] = 0.0
    return front_bad


# ---------------------------------------------------------------------------
#  Price-only oscillators
# ---------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def k_price_intensity(open_, high, low, close, n_to_smooth, out):
    n = close.shape[0]
    if n_to_smooth < 1:
        n_to_smooth = 1
    denom = high[0] - low[0]
    if denom < 1.e-60:
        denom = 1.e-60
    out[0] = (close[0] - open_[0]) / denom
    for icase in range(1, n):
        denom = high[icase] - low[icase]
        if high[icase] - close[icase - 1] > denom:
            denom = high[icase] - close[icase - 1]
        if close[icase - 1] - low[icase] > denom:
            denom = close[icase - 1] - low[icase]
        if denom < 1.e-60:
            denom = 1.e-60
        out[icase] = (close[icase] - open_[icase]) / denom
    if n_to_smooth > 1:
        alpha = 2.0 / (n_to_smooth + 1.0)
        smoothed = out[0]
        for icase in range(1, n):
            smoothed = alpha * out[icase] + (1.0 - alpha) * smoothed
            out[icase] = smoothed
    for icase in range(n):
        out[icase] = 100.0 * normal_cdf(0.8 * math.sqrt(float(n_to_smooth)) * out[icase]) - 50.0
    return 0


@njit(cache=True, error_model="numpy")
def _dm(high, low, icase):
    dmplus = high[icase] - high[icase - 1]
    dmminus = low[icase - 1] - low[icase]
    if dmplus >= dmminus:
        dmminus = 0.0
    else:
        dmplus = 0.0
    if dmplus < 0.0:
        dmplus = 0.0
    if dmminus < 0.0:
        dmminus = 0.0
    return dmplus, dmminus


@njit(cache=True, error_model="numpy")
def _true_range(high, low, close, icase):
    term = high[icase] - low[icase]
    if high[icase] - close[icase - 1] > term:
        term = high[icase] - close[icase - 1]
    if close[icase - 1] - low[icase] > term:
        term = close[icase - 1] - low[icase]
    return term


@njit(cache=True, error_model="numpy")
def k_adx(high, low, close, lookback, out):
    n = close.shape[0]
    front_bad = 2 * lookback - 1
    out[0] = 0.0

    DMSplus = 0.0
    DMSminus = 0.0
    ATR = 0.0
    ADX = 0.0
    for icase in range(1, lookback + 1):
        DMplus, DMminus = _dm(high, low, icase)
        DMSplus += DMplus
        DMSminus += DMminus
        ATR += _true_range(high, low, close, icase)
        DIplus = DMSplus / (ATR + 1.e-10)
        DIminus = DMSminus / (ATR + 1.e-10)
        ADX = abs(DIplus - DIminus) / (DIplus + DIminus + 1.e-10)
        out[icase] = 100.0 * ADX

    for icase in range(lookback + 1, 2 * lookback):
        DMplus, DMminus = _dm(high, low, icase)
        DMSplus = (lookback - 1.0) / lookback * DMSplus + DMplus
        DMSminus = (lookback - 1.0) / lookback * DMSminus + DMminus
        ATR = (lookback - 1.0) / lookback * ATR + _true_range(high, low, close, icase)
        DIplus = DMSplus / (ATR + 1.e-10)
        DIminus = DMSminus / (ATR + 1.e-10)
        ADX += abs(DIplus - DIminus) / (DIplus + DIminus + 1.e-10)
        out[icase] = 100.0 * ADX / (icase - lookback + 1)
    ADX /= lookback

    for icase in range(2 * lookback, n):
        DMplus, DMminus = _dm(high, low, icase)
        DMSplus = (lookback - 1.0) / lookback * DMSplus + DMplus
        DMSminus = (lookback - 1.0) / lookback * DMSminus + DMminus
        ATR = (lookback - 1.0) / lookback * ATR + _true_range(high, low, close, icase)
        DIplus = DMSplus / (ATR + 1.e-10)
        DIminus = DMSminus / (ATR + 1.e-10)
        term = abs(DIplus - DIminus) / (DIplus + DIminus + 1.e-10)
        ADX = (lookback - 1.0) / lookback * ADX + term / lookback
        out[icase] = 100.0 * ADX
    return front_bad


@njit(cache=True, error_model="numpy")
def k_aroon(high, low, lookback, mode, out):
    """mode: 0 up, 1 down, 2 diff."""
    n = high.shape[0]
    front_bad = lookback
    out[0] = 0.0 if mode == 2 else 50.0
    for icase in range(1, n):
        imax = icase
        imin = icase
        if mode == 0 or mode == 2:
            xmax = high[icase]
            for i in range(icase - 1, icase - lookback - 1, -1):
                if i < 0:
                    break
                if high[i] > xmax:
                    xmax = high[i]
                    imax = i
        if mode == 1 or mode == 2:
            xmin = low[icase]
            for i in range(icase - 1, icase - lookback - 1, -1):
                if i < 0:
                    break
                if low[i] < xmin:
                    xmin = low[i]
                    imin = i
        if mode == 0:
            out[icase] = 100.0 * (lookback - (icase - imax)) / lookback
        elif mode == 1:
            out[icase] = 100.0 * (lookback - (icase - imin)) / lookback
        else:
            max_val = 100.0 * (lookback - (icase - imax)) / lookback
            min_val = 100.0 * (lookback - (icase - imin)) / lookback
            out[icase] = max_val - min_val
    return front_bad


@njit(cache=True, error_model="numpy")
def k_close_minus_ma(high, low, close, lookback, atr_length, out):
    n = close.shape[0]
    front_bad = lookback if lookback > atr_length else atr_length
    for icase in range(min(front_bad, n)):
        out[icase] = 0.0
    for icase in range(front_bad, n):
        s = 0.0
        for k in range(icase - lookback, icase):
            s += math.log(close[k])
        s /= lookback
        denom = atr(1, icase, atr_length, high, low, close)
        if denom > 0.0:
            denom *= math.sqrt(lookback + 1.0)
            out[icase] = (math.log(close[icase]) - s) / denom
            out[icase] = 100.0 * normal_cdf(1.0 * out[icase]) - 50.0
        else:
            out[icase] = 0.0
    return front_bad


@njit(cache=True, error_model="numpy")
def k_price_change_osc(high, low, close, short_length, mult, out):
    n = close.shape[0]
    if mult < 2:
        mult = 2
    long_length = short_length * mult
    front_bad = long_length
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad):
        out[icase] = 0.0
    for icase in range(front_bad, n):
        short_sum = 0.0
        for k in range(icase - short_length + 1, icase + 1):
            short_sum += abs(math.log(close[k] / close[k - 1]))
        long_sum = short_sum
        for k in range(icase - long_length + 1, icase - short_length + 1):
            long_sum += abs(math.log(close[k] / close[k - 1]))
        short_sum /= short_length
        long_sum /= long_length
        denom = 0.36 + 1.0 / short_length
        v = math.log(0.5 * mult) / 1.609
        denom += 0.7 * v
        denom *= atr(1, icase, long_length, high, low, close)
        if denom > 1.e-20:
            out[icase] = (short_sum - long_sum) / denom
            out[icase] = 100.0 * normal_cdf(4.0 * out[icase]) - 50.0
        else:
            out[icase] = 0.0
    return front_bad


@njit(cache=True, error_model="numpy")
def k_variance_ratio(close, short_length, mult, use_change, out):
    n = close.shape[0]
    if mult < 2:
        mult = 2
    long_length = short_length * mult
    if use_change:
        front_bad = long_length
    else:
        front_bad = long_length - 1
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad):
        out[icase] = 0.0
    for icase in range(front_bad, n):
        denom = variance(use_change, icase, long_length, close)
        if denom > 0.0:
            out[icase] = variance(use_change, icase, short_length, close) / denom
        else:
            out[icase] = 1.0
        if use_change:
            out[icase] = 100.0 * F_CDF(4, 4 * mult, out[icase]) - 50.0
        else:
            out[icase] = 100.0 * F_CDF(2, 2 * mult, mult * out[icase]) - 50.0
    return front_bad


# ---------------------------------------------------------------------------
#  Volume indicators
# ---------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def _first_volume(volume):
    n = volume.shape[0]
    fv = 0
    while fv < n:
        if volume[fv] > 0:
            break
        fv += 1
    return fv


@njit(cache=True, error_model="numpy")
def k_intraday_intensity(high, low, close, volume, lookback, n_to_smooth, money_flow, out):
    n = close.shape[0]
    front_bad = lookback - 1
    first_volume = _first_volume(volume)
    front_bad += first_volume
    if front_bad > n:
        front_bad = n

    for icase in range(first_volume, n):
        if high[icase] > low[icase]:
            out[icase] = (100.0 * (2.0 * close[icase] - high[icase] - low[icase])
                          / (high[icase] - low[icase]) * volume[icase])
        else:
            out[icase] = 0.0

    if lookback > 1:
        for icase in range(n - 1, front_bad - 1, -1):
            s = 0.0
            for i in range(lookback):
                s += out[icase - i]
            out[icase] = s / lookback

    if money_flow:
        for icase in range(front_bad, n):
            s = 0.0
            for i in range(lookback):
                s += volume[icase - i]
            s /= lookback
            if s > 0.0:
                out[icase] /= s
            else:
                out[icase] = 0.0
    elif n_to_smooth > 1:
        alpha = 2.0 / (n_to_smooth + 1.0)
        smoothed = volume[first_volume] if first_volume < n else 0.0
        for icase in range(first_volume, n):
            smoothed = alpha * volume[icase] + (1.0 - alpha) * smoothed
            if smoothed > 0.0:
                out[icase] /= smoothed
            else:
                out[icase] = 0.0

    for icase in range(front_bad):
        out[icase] = 0.0
    return front_bad


@njit(cache=True, error_model="numpy")
def k_reactivity(high, low, close, volume, lookback, multiplier, out):
    n = close.shape[0]
    front_bad = lookback
    first_volume = _first_volume(volume)
    front_bad += first_volume
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad):
        out[icase] = 0.0
    if first_volume >= n:
        return front_bad

    alpha = 2.0 / (lookback * multiplier + 1)  # multiplier is a double in the C++

    lowest = low[first_volume]
    highest = high[first_volume]
    smoothed_range = highest - lowest
    smoothed_volume = volume[first_volume]
    for icase in range(first_volume + 1, min(first_volume + lookback, n)):
        if high[icase] > highest:
            highest = high[icase]
        if low[icase] < lowest:
            lowest = low[icase]
        smoothed_range = alpha * (highest - lowest) + (1.0 - alpha) * smoothed_range
        smoothed_volume = alpha * volume[icase] + (1.0 - alpha) * smoothed_volume

    for icase in range(front_bad, n):
        lowest = low[icase]
        highest = high[icase]
        for i in range(1, lookback + 1):
            if high[icase - i] > highest:
                highest = high[icase - i]
            if low[icase - i] < lowest:
                lowest = low[icase - i]
        smoothed_range = alpha * (highest - lowest) + (1.0 - alpha) * smoothed_range
        smoothed_volume = alpha * volume[icase] + (1.0 - alpha) * smoothed_volume
        aspect_ratio = (highest - lowest) / smoothed_range
        if volume[icase] > 0.0 and smoothed_volume > 0.0:
            aspect_ratio /= volume[icase] / smoothed_volume
        else:
            aspect_ratio = 1.0
        out[icase] = aspect_ratio * (close[icase] - close[icase - lookback])
        out[icase] /= smoothed_range
        out[icase] = 100.0 * normal_cdf(0.6 * out[icase]) - 50.0
    return front_bad


@njit(cache=True, error_model="numpy")
def k_price_volume_fit(close, volume, lookback, out):
    n = close.shape[0]
    front_bad = lookback - 1
    front_bad += _first_volume(volume)
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad):
        out[icase] = 0.0
    for icase in range(front_bad, n):
        xmean = 0.0
        ymean = 0.0
        for i in range(lookback):
            k = icase - i
            xmean += math.log(volume[k] + 1.0)
            ymean += math.log(close[k])
        xmean /= lookback
        ymean /= lookback
        xss = 0.0
        xy = 0.0
        for i in range(lookback):
            k = icase - i
            xdiff = math.log(volume[k] + 1.0) - xmean
            ydiff = math.log(close[k]) - ymean
            xss += xdiff * xdiff
            xy += xdiff * ydiff
        coef = xy / (xss + 1.e-30)
        out[icase] = 100.0 * normal_cdf(9.0 * coef) - 50.0
    return front_bad


@njit(cache=True, error_model="numpy")
def k_volume_weighted_ma_ratio(close, volume, lookback, out):
    n = close.shape[0]
    front_bad = lookback - 1
    front_bad += _first_volume(volume)
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad):
        out[icase] = 0.0
    for icase in range(front_bad, n):
        s = 0.0
        numer = 0.0
        denom = 0.0
        for k in range(icase - lookback + 1, icase + 1):
            numer += volume[k] * close[k]
            denom += close[k]
            s += volume[k]
        if s > 0.0:
            out[icase] = 1000.0 * math.log(lookback * numer / (s * denom)) / math.sqrt(float(lookback))
            out[icase] = 100.0 * normal_cdf(out[icase]) - 50.0
        else:
            out[icase] = 0.0
    return front_bad


@njit(cache=True, error_model="numpy")
def k_on_balance_volume(close, volume, lookback, delta, delta_length, out):
    n = close.shape[0]
    front_bad = lookback
    front_bad += _first_volume(volume)
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad):
        out[icase] = 0.0
    for icase in range(front_bad, n):
        signed_volume = 0.0
        total_volume = 0.0
        for i in range(lookback):
            if close[icase - i] > close[icase - i - 1]:
                signed_volume += volume[icase - i]
            elif close[icase - i] < close[icase - i - 1]:
                signed_volume -= volume[icase - i]
            total_volume += volume[icase - i]
        if total_volume <= 0.0:
            out[icase] = 0.0
            continue
        value = signed_volume / total_volume
        value *= math.sqrt(float(lookback))
        out[icase] = 100.0 * normal_cdf(0.6 * value) - 50.0

    if delta:
        if delta_length < 1:
            delta_length = 1
        front_bad += delta_length
        if front_bad > n:
            front_bad = n
        for icase in range(n - 1, front_bad - 1, -1):
            out[icase] -= out[icase - delta_length]
    return front_bad


@njit(cache=True, error_model="numpy")
def k_volume_index(close, volume, lookback, positive, out):
    n = close.shape[0]
    volatility_length = 2 * lookback
    if volatility_length < 250:
        volatility_length = 250
    front_bad = volatility_length
    front_bad += _first_volume(volume)
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad):
        out[icase] = 0.0
    for icase in range(front_bad, n):
        s = 0.0
        if positive:
            for i in range(lookback):
                if volume[icase - i] > volume[icase - i - 1]:
                    s += math.log(close[icase - i] / close[icase - i - 1])
        else:
            for i in range(lookback):
                if volume[icase - i] < volume[icase - i - 1]:
                    s += math.log(close[icase - i] / close[icase - i - 1])
        s /= math.sqrt(float(lookback))
        denom = math.sqrt(variance(1, icase, volatility_length, close))
        if denom > 0.0:
            s /= denom
            out[icase] = 100.0 * normal_cdf(0.5 * s) - 50.0
        else:
            out[icase] = 0.0
    return front_bad


@njit(cache=True, error_model="numpy")
def k_volume_momentum(volume, short_length, mult, out):
    n = volume.shape[0]
    if mult < 2:
        mult = 2
    long_length = short_length * mult
    front_bad = long_length - 1
    front_bad += _first_volume(volume)
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad):
        out[icase] = 0.0
    denom = math.exp(math.log(float(mult)) / 3.0)
    for icase in range(front_bad, n):
        short_sum = 0.0
        for k in range(icase - short_length + 1, icase + 1):
            short_sum += volume[k]
        long_sum = short_sum
        for k in range(icase - long_length + 1, icase - short_length + 1):
            long_sum += volume[k]
        short_sum /= short_length
        long_sum /= long_length
        if long_sum > 0.0 and short_sum > 0.0:
            out[icase] = math.log(short_sum / long_sum) / denom
            out[icase] = 100.0 * normal_cdf(3.0 * out[icase]) - 50.0
        else:
            out[icase] = 0.0
    return front_bad


# ---------------------------------------------------------------------------
#  Information-theory indicators
# ---------------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def k_entropy(close, word_length, mult, out):
    n = close.shape[0]
    needed = 1
    for _ in range(word_length):
        needed *= 2
    needed *= mult
    needed += 1
    front_bad = needed - 1
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad):
        out[icase] = 0.0
    work = np.empty(front_bad + 1)
    for icase in range(front_bad, n):
        ik = 0
        for k in range(icase, icase - front_bad - 1, -1):
            work[ik] = close[k]
            ik += 1
        value = _entropy(needed, word_length, work)
        if word_length == 1:
            value = 1.0 - math.exp(math.log(1.00000001 - value) / 5)
            mean = 0.6
            out[icase] = 100.0 * normal_cdf(8.0 * (value - mean)) - 50.0
        else:
            value = 1.0 - math.exp(math.log(1.0 - value) / word_length)
            mean = 1.0 / word_length + 0.35
            out[icase] = 100.0 * normal_cdf(8.0 * (value - mean)) - 50.0
    return front_bad


@njit(cache=True, error_model="numpy")
def k_mutual_information(close, word_length, mult, out):
    n = close.shape[0]
    needed = 2
    for _ in range(word_length):
        needed *= 2
    needed *= mult
    needed += 1
    front_bad = needed - 1
    if front_bad > n:
        front_bad = n
    for icase in range(front_bad):
        out[icase] = 0.0
    work = np.empty(front_bad + 1)
    for icase in range(front_bad, n):
        ik = 0
        for k in range(icase, icase - front_bad - 1, -1):
            work[ik] = close[k]
            ik += 1
        value = _mut_inf(needed, word_length, work)
        value = value * mult * math.sqrt(float(word_length)) - 0.12 * word_length - 0.04
        out[icase] = 100.0 * normal_cdf(3.0 * value) - 50.0
    return front_bad


@njit(cache=True, error_model="numpy")
def _igamma_compress(out, front_bad):
    for icase in range(front_bad, out.shape[0]):
        out[icase] = 100.0 * igamma(2.0, out[icase] / 3.0) - 50.0


# ---------------------------------------------------------------------------
#  Dispatcher
# ---------------------------------------------------------------------------

@dataclass
class VarResult:
    """What comp_var() returns: the series plus its valid range."""
    values: np.ndarray
    n_done: int
    first_date: int   # index of the first valid case (C++ name kept)
    last_date: int    # index of the last valid case
    ret_val: int = ERROR_OK


_FTI_WHICH = {VAR_FTI_LOWPASS: 0, VAR_FTI_BEST_PERIOD: 1,
              VAR_FTI_BEST_WIDTH: 2, VAR_FTI_BEST_FTI: 3}


def comp_var(var_num, p1, p2, p3, p4, open_, high, low, close, volume):
    """Compute one variable.  p1..p4 are the (clamped) script parameters as floats."""
    n = close.shape[0]
    out = np.zeros(n)
    ret_val = ERROR_OK
    v = var_num

    if v == VAR_RSI:
        fb = k_rsi(close, _ip(p1), out)
    elif v == VAR_DETRENDED_RSI:
        fb = k_detrended_rsi(close, _ip(p1), _ip(p2), _ip(p3), out)
    elif v == VAR_STOCHASTIC:
        fb = k_stochastic(high, low, close, _ip(p1), _ip(p2), out)
    elif v == VAR_STOCHASTIC_RSI:
        fb = k_stochastic_rsi(close, _ip(p1), _ip(p2), _ip(p3), out)
    elif v == VAR_MA_DIFF:
        fb = k_ma_diff(high, low, close, _ip(p1), _ip(p2), _ip(p3), out)
    elif v == VAR_MACD:
        fb = k_macd(high, low, close, _ip(p1), _ip(p2), _ip(p3), out)
    elif v == VAR_PPO:
        fb = k_ppo(close, _ip(p1), _ip(p2), _ip(p3), out)
    elif v in (VAR_LINEAR_TREND, VAR_QUADRATIC_TREND, VAR_CUBIC_TREND):
        order = {VAR_LINEAR_TREND: 1, VAR_QUADRATIC_TREND: 2, VAR_CUBIC_TREND: 3}[v]
        fb = k_trend(high, low, close, _ip(p1), _ip(p2), order, out)
    elif v == VAR_PRICE_INTENSITY:
        fb = k_price_intensity(open_, high, low, close, _ip(p1), out)
    elif v == VAR_ADX:
        fb = k_adx(high, low, close, _ip(p1), out)
    elif v in (VAR_AROON_UP, VAR_AROON_DOWN, VAR_AROON_DIFF):
        mode = {VAR_AROON_UP: 0, VAR_AROON_DOWN: 1, VAR_AROON_DIFF: 2}[v]
        fb = k_aroon(high, low, _ip(p1), mode, out)
    elif v == VAR_CLOSE_MINUS_MA:
        fb = k_close_minus_ma(high, low, close, _ip(p1), _ip(p2), out)
    elif v in (VAR_LINEAR_DEVIATION, VAR_QUADRATIC_DEVIATION, VAR_CUBIC_DEVIATION):
        order = {VAR_LINEAR_DEVIATION: 1, VAR_QUADRATIC_DEVIATION: 2, VAR_CUBIC_DEVIATION: 3}[v]
        lookback = max(_ip(p1), order + 2)
        fb = k_deviation(close, lookback, order, out)
    elif v == VAR_PRICE_CHANGE_OSCILLATOR:
        fb = k_price_change_osc(high, low, close, _ip(p1), _ip(p2), out)
    elif v in (VAR_PRICE_VARIANCE_RATIO, VAR_CHANGE_VARIANCE_RATIO):
        fb = k_variance_ratio(close, _ip(p1), _ip(p2), int(v == VAR_CHANGE_VARIANCE_RATIO), out)
    elif v in (VAR_INTRADAY_INTENSITY, VAR_MONEY_FLOW):
        # MONEY FLOW reads only one script parameter; the C++ passes a stale
        # param2 that is never used on that path.
        fb = k_intraday_intensity(high, low, close, volume, _ip(p1), _ip(p2),
                                  v == VAR_MONEY_FLOW, out)
    elif v == VAR_REACTIVITY:
        fb = k_reactivity(high, low, close, volume, _ip(p1), float(_ip(p2)), out)
    elif v == VAR_PRICE_VOLUME_FIT:
        fb = k_price_volume_fit(close, volume, _ip(p1), out)
    elif v == VAR_VOLUME_WEIGHTED_MA_RATIO:
        fb = k_volume_weighted_ma_ratio(close, volume, _ip(p1), out)
    elif v in (VAR_NORMALIZED_ON_BALANCE_VOLUME, VAR_DELTA_ON_BALANCE_VOLUME):
        delta = v == VAR_DELTA_ON_BALANCE_VOLUME
        fb = k_on_balance_volume(close, volume, _ip(p1), delta, _ip(p2) if delta else 0, out)
    elif v in (VAR_NORMALIZED_POSITIVE_VOLUME_INDEX, VAR_NORMALIZED_NEGATIVE_VOLUME_INDEX):
        fb = k_volume_index(close, volume, _ip(p1), v == VAR_NORMALIZED_POSITIVE_VOLUME_INDEX, out)
    elif v == VAR_VOLUME_MOMENTUM:
        fb = k_volume_momentum(volume, _ip(p1), _ip(p2), out)
    elif v == VAR_ENTROPY:
        fb = k_entropy(close, _ip(p1), _ip(p2), out)
    elif v == VAR_MUTUAL_INFORMATION:
        fb = k_mutual_information(close, _ip(p1), _ip(p2), out)
    elif v in _FTI_WHICH:
        lookback, half_length, min_period, max_period = _ip(p1), _ip(p2), _ip(p3), _ip(p4)
        fb = min(lookback - 1, n)
        if (max_period < min_period or min_period < 2
                or 2 * half_length < max_period or lookback - half_length < 2):
            fb = n
            ret_val = ERROR_FTI
        out[:fb] = 0.0
        if ret_val == ERROR_OK:
            which = _FTI_WHICH[v]
            _fti.fti_series(close, fb, True, min_period, max_period, half_length,
                            lookback, 0.95, 0.20, which, out)
            if which == 3:
                _igamma_compress(out, fb)
    else:
        raise ValueError(f"Unknown variable code {var_num}")

    fb = int(fb)
    return VarResult(values=out, n_done=n - fb, first_date=fb, last_date=n - 1,
                     ret_val=ret_val)
