"""Low-level numerical routines ported from STATS.CPP, LEGENDRE.CPP, QSORTD.CPP
and the atr()/variance() helpers at the top of COMP_VAR.CPP.

Everything here mirrors the C++ operation order so that results agree with the
original to (nearly) the last bit.  Library replacements such as
scipy.stats.norm.cdf are deliberately NOT used: Masters' approximations differ
from the exact functions in the 7th-8th significant digit, which is visible in
the 5-decimal output after the 100*cdf-50 rescaling.
"""

import math

import numpy as np
from numba import njit

# error_model="numpy": float division by zero gives inf/NaN as in C,
# instead of raising ZeroDivisionError (numba's default, Python semantics).

PI = 3.141592653589793


@njit(cache=True, error_model="numpy")
def normal_cdf(z):
    """Normal CDF, accurate to 7.5e-8 (Abramowitz & Stegun 26.2.17)."""
    zz = abs(z)
    pdf = math.exp(-0.5 * zz * zz) / math.sqrt(2.0 * 3.141592653589793)
    t = 1.0 / (1.0 + zz * 0.2316419)
    poly = ((((1.330274429 * t - 1.821255978) * t + 1.781477937) * t -
             0.356563782) * t + 0.319381530) * t
    if z > 0.0:
        return 1.0 - pdf * poly
    return pdf * poly


@njit(cache=True, error_model="numpy")
def lgamma(x):
    """Log gamma, ACM algorithm 291 (Masters' version, not the C library's)."""
    if x <= 0.0:
        return 0.0
    if x < 7.0:
        result = 1.0
        z = x
        while z < 7.0:
            result *= z
            x = z
            z += 1.0
        x += 1.0
        result = -math.log(result)
    else:
        result = 0.0
    z = 1.0 / (x * x)
    return (result + (x - 0.5) * math.log(x) - x + .918938533204673 +
            (((-.000595238095238 * z + .000793650793651) * z -
              .002777777777778) * z + .083333333333333) / x)


@njit(cache=True, error_model="numpy")
def igamma(a, x):
    """Incomplete gamma (Press et al.)."""
    FPMIN = 1.e-30
    if x <= 0.0:
        return 0.0
    if x < (a + 1.0):
        ap = a
        dl = 1.0 / a
        s = dl
        while True:
            ap += 1.0
            dl *= x / ap
            s += dl
            if dl < 1.e-8 * s:
                break
        return s * math.exp(a * math.log(x) - x - lgamma(a))
    b = x + 1.0 - a
    c = 1.0 / FPMIN
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = i * (a - i)
        b += 2.0
        d = an * d + b
        if abs(d) < FPMIN:
            d = FPMIN
        c = b + an / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        dl = d * c
        h *= dl
        if abs(dl - 1.0) < 1.e-8:
            break
    return 1.0 - h * math.exp(a * math.log(x) - x - lgamma(a))


@njit(cache=True, error_model="numpy")
def _trunc(x):
    """C (int) cast: truncate toward zero."""
    return int(x)


@njit(cache=True, error_model="numpy")
def ibeta(p, q, x):
    """Incomplete beta, ACM algorithm 179 with modifications through 1976."""
    eps = 1.e-12
    eps1 = 1.e-98
    aleps1 = math.log(eps1)

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if p <= 0.0 or q <= 0.0:
        return -1.0

    if x > 0.5:
        temp = p
        p = q
        q = temp
        x = 1.0 - x
        switched_args = True
    else:
        switched_args = False

    ps = q - _trunc(q)
    if ps == 0.0:
        ps = 1.0

    px = p * math.log(x)
    pq = lgamma(p + q)
    p1 = lgamma(p)
    d4 = math.log(p)

    term = px + lgamma(ps + p) - lgamma(ps) - d4 - p1

    if _trunc(term / aleps1) == 0:
        infsum = math.exp(term)
        cnt = infsum * p
        wh = 1.0
        while True:
            cnt *= (wh - ps) * x / wh
            term = cnt / (p + wh)
            infsum += term
            if term / eps <= infsum:
                break
            wh += 1.0
    else:
        infsum = 0.0

    finsum = 0.0
    if q > 1.0:
        xb = px + q * math.log(1.0 - x) + pq - p1 - math.log(q) - lgamma(q)
        ib = _trunc(xb / aleps1)
        if ib < 0:
            ib = 0
        xfac = 1.0 / (1.0 - x)
        term = math.exp(xb - ib * aleps1)
        ps = q
        wh = q - 1
        while wh > 0.0:
            px = ps * xfac / (p + wh)
            if px <= 1.0 and ((term / eps <= finsum) or (term <= eps1 / px)):
                break
            ps = wh
            term *= px
            if term > 1.0:
                ib -= 1
                term *= eps1
            if ib == 0:
                finsum += term
            wh -= 1

    prob = finsum + infsum
    if switched_args:
        return 1.0 - prob
    return prob


@njit(cache=True, error_model="numpy")
def F_CDF(ndf1, ndf2, F):
    """F distribution CDF.  ndf1 and ndf2 are integers, as in the C++."""
    prob = 1.0 - ibeta(0.5 * ndf2, 0.5 * ndf1, ndf2 / (ndf2 + ndf1 * F))
    if prob < 0.0:
        prob = 0.0
    if prob > 1.0:
        prob = 1.0
    return prob


@njit(cache=True, error_model="numpy")
def legendre_3(n):
    """First, second and third-order normalized orthogonal coefs for n points."""
    c1 = np.empty(n)
    c2 = np.empty(n)
    c3 = np.empty(n)

    s = 0.0
    for i in range(n):
        c1[i] = 2.0 * i / (n - 1.0) - 1.0
        s += c1[i] * c1[i]
    s = math.sqrt(s)
    for i in range(n):
        c1[i] /= s

    s = 0.0
    for i in range(n):
        c2[i] = c1[i] * c1[i]
        s += c2[i]
    mean = s / n
    s = 0.0
    for i in range(n):
        c2[i] -= mean
        s += c2[i] * c2[i]
    s = math.sqrt(s)
    for i in range(n):
        c2[i] /= s

    s = 0.0
    for i in range(n):
        c3[i] = c1[i] * c1[i] * c1[i]
        s += c3[i]
    mean = s / n
    s = 0.0
    for i in range(n):
        c3[i] -= mean
        s += c3[i] * c3[i]
    s = math.sqrt(s)
    for i in range(n):
        c3[i] /= s

    proj = 0.0
    for i in range(n):
        proj += c1[i] * c3[i]
    s = 0.0
    for i in range(n):
        c3[i] -= proj * c1[i]
        s += c3[i] * c3[i]
    s = math.sqrt(s)
    for i in range(n):
        c3[i] /= s

    return c1, c2, c3


@njit(cache=True, error_model="numpy")
def qsortdsi(first, last, data, slave):
    """Masters' quicksort of data with an int slave array, ported exactly.

    The algorithm is not stable, so the order of tied keys (and hence of their
    slave indices) depends on these exact steps; FTI relies on that order.
    The recursion is replaced by an explicit stack.  The two partitions are
    disjoint, so the order they are processed in does not change the result.
    """
    if last < first:
        return
    stack = np.empty(2 * (last - first + 2) + 64, dtype=np.int64)
    sp = 0
    stack[sp] = first
    stack[sp + 1] = last
    sp += 2
    while sp > 0:
        sp -= 2
        first = stack[sp]
        last = stack[sp + 1]
        split = data[(first + last) // 2]
        lower = first
        upper = last
        while True:
            while split > data[lower]:
                lower += 1
            while split < data[upper]:
                upper -= 1
            if lower == upper:
                lower += 1
                upper -= 1
            elif lower < upper:
                itemp = slave[lower]
                slave[lower] = slave[upper]
                slave[upper] = itemp
                ftemp = data[lower]
                data[lower] = data[upper]
                data[upper] = ftemp
                lower += 1
                upper -= 1
            if not (lower <= upper):
                break
        if first < upper:
            stack[sp] = first
            stack[sp + 1] = upper
            sp += 2
        if lower < last:
            stack[sp] = lower
            stack[sp + 1] = last
            sp += 2


@njit(cache=True, error_model="numpy")
def qsortd(first, last, data):
    """Masters' value-only quicksort (qsortd), ported exactly.

    For finite values without signed zeros any correct sort gives the same
    array; the exact port also keeps -0.0/0.0 and NaN placement identical.
    """
    if last < first:
        return
    stack = np.empty(2 * (last - first + 2) + 64, dtype=np.int64)
    sp = 0
    stack[sp] = first
    stack[sp + 1] = last
    sp += 2
    while sp > 0:
        sp -= 2
        first = stack[sp]
        last = stack[sp + 1]
        split = data[(first + last) // 2]
        lower = first
        upper = last
        while True:
            while split > data[lower]:
                lower += 1
            while split < data[upper]:
                upper -= 1
            if lower == upper:
                lower += 1
                upper -= 1
            elif lower < upper:
                ftemp = data[lower]
                data[lower] = data[upper]
                data[upper] = ftemp
                lower += 1
                upper -= 1
            if not (lower <= upper):
                break
        if first < upper:
            stack[sp] = first
            stack[sp + 1] = upper
            sp += 2
        if lower < last:
            stack[sp] = lower
            stack[sp + 1] = last
            sp += 2


@njit(cache=True, error_model="numpy")
def qsortds(first, last, data, slave):
    """Masters' quicksort of data with a double slave array (qsortds), ported
    exactly.  Unstable: the order of ties (and their slaves) follows the C++,
    which the Spearman rank sums in PAIRED depend on."""
    if last < first:
        return
    stack = np.empty(2 * (last - first + 2) + 64, dtype=np.int64)
    sp = 0
    stack[sp] = first
    stack[sp + 1] = last
    sp += 2
    while sp > 0:
        sp -= 2
        first = stack[sp]
        last = stack[sp + 1]
        split = data[(first + last) // 2]
        lower = first
        upper = last
        while True:
            while split > data[lower]:
                lower += 1
            while split < data[upper]:
                upper -= 1
            if lower == upper:
                lower += 1
                upper -= 1
            elif lower < upper:
                ftemp = slave[lower]
                slave[lower] = slave[upper]
                slave[upper] = ftemp
                ftemp = data[lower]
                data[lower] = data[upper]
                data[upper] = ftemp
                lower += 1
                upper -= 1
            if not (lower <= upper):
                break
        if first < upper:
            stack[sp] = first
            stack[sp + 1] = upper
            sp += 2
        if lower < last:
            stack[sp] = lower
            stack[sp + 1] = last
            sp += 2


@njit(cache=True, error_model="numpy")
def _int32_product(a, b):
    """a * b with C int (32-bit) wraparound, as in STATS.CPP's U_test."""
    v = (a * b) & 0xFFFFFFFF
    if v >= 0x80000000:
        v -= 0x100000000
    return v


@njit(cache=True, error_model="numpy")
def u_test(n1, x1, n2, x2, iwork, work):
    """Masters' Mann-Whitney U test (U_test in STATS.CPP), ported exactly.

    iwork and work are work vectors at least n1+n2 long.  Returns (U, z),
    where z is the normal approximation (positive when x2 tends to exceed x1).
    """
    for i in range(n1):
        work[i] = x1[i]
        iwork[i] = 0
    for i in range(n2):
        work[n1 + i] = x2[i]
        iwork[n1 + i] = 1

    n = n1 + n2
    qsortdsi(0, n - 1, work, iwork)

    tie_correc = 0.0
    j = 0
    while j < n:
        val = work[j]
        k = j + 1
        while k < n:
            if work[k] > val:
                break
            k += 1
        ntied = k - j
        tie_correc += float(ntied) * ntied * ntied - ntied
        rank = 0.5 * (float(j) + float(k) + 1.0)
        while j < k:
            work[j] = rank
            j += 1

    U = 0.0
    for i in range(n):
        if not iwork[i]:
            U += work[i]

    n1n2 = _int32_product(n1, n2)   # an int product in the C++
    U = n1n2 + 0.5 * (n1 * (n1 + 1.0)) - U

    dn = float(n)
    term1 = n1n2 / (dn * (dn - 1.0))
    term2 = (dn * dn * dn - dn - tie_correc) / 12.0
    z = (0.5 * n1 * n2 - U) / math.sqrt(term1 * term2)
    return U, z


@njit(cache=True, error_model="numpy")
def atr(use_log, icase, length, high, low, close):
    """Historical average true range over `length` bars ending at icase."""
    if length == 0:
        if use_log:
            return math.log(high[icase] / low[icase])
        return high[icase] - low[icase]

    s = 0.0
    for i in range(icase - length + 1, icase + 1):
        if use_log:
            term = high[i] / low[i]
            if high[i] / close[i - 1] > term:
                term = high[i] / close[i - 1]
            if close[i - 1] / low[i] > term:
                term = close[i - 1] / low[i]
            s += math.log(term)
        else:
            term = high[i] - low[i]
            if high[i] - close[i - 1] > term:
                term = high[i] - close[i - 1]
            if close[i - 1] - low[i] > term:
                term = close[i - 1] - low[i]
            s += term
    return s / length


@njit(cache=True, error_model="numpy")
def variance(use_change, icase, length, prices):
    """Historical variance of log prices (or log changes if use_change)."""
    s = 0.0
    for i in range(icase - length + 1, icase + 1):
        if use_change:
            term = math.log(prices[i] / prices[i - 1])
        else:
            term = math.log(prices[i])
        s += term
    mean = s / length

    s = 0.0
    for i in range(icase - length + 1, icase + 1):
        if use_change:
            term = math.log(prices[i] / prices[i - 1]) - mean
        else:
            term = math.log(prices[i]) - mean
        s += term * term
    return s / length
