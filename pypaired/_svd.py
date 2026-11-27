"""Singular value decomposition and back-substitution, ported line by line from
SVDCMP.CPP (class SingularValueDecomp, used with save_a=1 by Purify).

Matrices are flat row-major float64 arrays: a and u are rows x cols, v is
cols x cols.  numpy.linalg is deliberately not used: LAPACK's SVD gives
different bits.  `state` is a 1-element array holding the C++ member `norm`.
"""

import math

from numba import njit


@njit(cache=True, error_model="numpy")
def root_ss(x, y):
    if x < 0.0:
        x = -x
    if y < 0.0:
        y = -y
    if x > y:
        ratio = y / x
        return x * math.sqrt(ratio * ratio + 1.0)
    elif y == 0.0:
        return 0.0
    ratio = x / y
    return y * math.sqrt(ratio * ratio + 1.0)


@njit(cache=True, error_model="numpy")
def _bid1(col, m, rows, cols, scale):
    s = 0.0
    for i in range(col, rows):
        m[i * cols + col] /= scale
        fac = m[i * cols + col]
        s += fac * fac
    rv = math.sqrt(s)
    diag = m[col * cols + col]
    if diag > 0.0:
        rv = -rv
    fac = 1.0 / (diag * rv - s)
    m[col * cols + col] = diag - rv

    for j in range(col + 1, cols):
        s = 0.0
        for i in range(col, rows):
            s += m[i * cols + col] * m[i * cols + j]
        s *= fac
        for i in range(col, rows):
            m[i * cols + j] += s * m[i * cols + col]

    for i in range(col, rows):
        m[i * cols + col] *= scale
    return rv


@njit(cache=True, error_model="numpy")
def _bid2(col, m, rows, cols, scale, work):
    s = 0.0
    for i in range(col + 1, cols):
        m[col * cols + i] /= scale
        fac = m[col * cols + i]
        s += fac * fac

    rv = math.sqrt(s)
    diag = m[col * cols + col + 1]
    if diag > 0.0:
        rv = -rv

    m[col * cols + col + 1] = diag - rv
    fac = 1.0 / (diag * rv - s)
    for i in range(col + 1, cols):
        work[i] = fac * m[col * cols + i]

    for j in range(col + 1, rows):
        s = 0.0
        for i in range(col + 1, cols):
            s += m[j * cols + i] * m[col * cols + i]
        for i in range(col + 1, cols):
            m[j * cols + i] += s * work[i]
    for i in range(col + 1, cols):
        m[col * cols + i] *= scale
    return rv


@njit(cache=True, error_model="numpy")
def _bidiag(m, rows, cols, w, work, state):
    norm = 0.0
    temp = 0.0
    scale = 0.0
    for col in range(cols):
        work[col] = scale * temp

        scale = 0.0
        for k in range(col, rows):
            scale += abs(m[k * cols + col])
        if scale > 0.0:
            w[col] = scale * _bid1(col, m, rows, cols, scale)
        else:
            w[col] = 0.0

        scale = 0.0
        for k in range(col + 1, cols):
            scale += abs(m[col * cols + k])
        if scale > 0.0:
            temp = _bid2(col, m, rows, cols, scale, work)
        else:
            temp = 0.0

        testnorm = abs(w[col]) + abs(work[col])
        if testnorm > norm:
            norm = testnorm
    state[0] = norm


@njit(cache=True, error_model="numpy")
def _right(m, cols, v, work):
    denom = 0.0
    for col in range(cols - 1, -1, -1):
        if denom != 0.0:
            temp = 1.0 / m[col * cols + col + 1]
            for i in range(col + 1, cols):
                v[i * cols + col] = temp * m[col * cols + i] / denom
            for i in range(col + 1, cols):
                s = 0.0
                for j in range(col + 1, cols):
                    s += v[j * cols + i] * m[col * cols + j]
                for j in range(col + 1, cols):
                    v[j * cols + i] += s * v[j * cols + col]
        denom = work[col]
        for i in range(col + 1, cols):
            v[col * cols + i] = 0.0
            v[i * cols + col] = 0.0
        v[col * cols + col] = 1.0


@njit(cache=True, error_model="numpy")
def _left(m, rows, cols, w):
    for col in range(cols - 1, -1, -1):
        for i in range(col + 1, cols):
            m[col * cols + i] = 0.0
        if w[col] == 0.0:
            for i in range(col, rows):
                m[i * cols + col] = 0.0
        else:
            fac = 1.0 / w[col]
            temp = fac / m[col * cols + col]
            for i in range(col + 1, cols):
                s = 0.0
                for j in range(col + 1, rows):
                    s += m[j * cols + col] * m[j * cols + i]
                s *= temp
                for j in range(col, rows):
                    m[j * cols + i] += s * m[j * cols + col]
            for i in range(col, rows):
                m[i * cols + col] *= fac
        m[col * cols + col] += 1.0


@njit(cache=True, error_model="numpy")
def _cancel(low, high, m, rows, cols, w, work, norm):
    lm1 = low - 1
    sine = 1.0
    for col in range(low, high + 1):
        leg1 = sine * work[col]
        if abs(leg1) + norm != norm:
            leg2 = w[col]
            svhypot = root_ss(leg1, leg2)
            w[col] = svhypot
            sine = -leg1 / svhypot
            cosine = leg2 / svhypot
            for row in range(rows):
                x = m[row * cols + col]
                y = m[row * cols + lm1]
                m[row * cols + col] = x * cosine - y * sine
                m[row * cols + lm1] = x * sine + y * cosine


@njit(cache=True, error_model="numpy")
def _qr(low, high, m, rows, cols, w, v, work):
    wh = w[high]
    whm1 = w[high - 1]
    wkh = work[high]
    wkhm1 = work[high - 1]
    temp = 2.0 * wkh * whm1
    if temp != 0.0:
        temp = ((whm1 + wh) * (whm1 - wh) + (wkhm1 + wkh) * (wkhm1 - wkh)) / temp
    else:
        temp = 0.0

    svhypot = root_ss(temp, 1.0)
    if temp < 0.0:
        svhypot = -svhypot

    ww = w[low]
    wk = wkh * (whm1 / (temp + svhypot) - wkh) + (ww + wh) * (ww - wh)
    if ww != 0.0:
        wk /= ww
    else:
        wk = 0.0

    sine = 1.0
    cosine = 1.0

    for col in range(low, high):
        x = work[col + 1]
        ty = sine * x
        x *= cosine
        svhypot = root_ss(wk, ty)
        work[col] = svhypot
        cosine = wk / svhypot
        sine = ty / svhypot
        tx = ww * cosine + x * sine
        x = x * cosine - ww * sine
        y = w[col + 1]
        ty = y * sine
        y *= cosine
        # qr_vrot
        for row in range(cols):
            p = row * cols + col
            xv = v[p]
            yv = v[p + 1]
            v[p] = xv * cosine + yv * sine
            v[p + 1] = yv * cosine - xv * sine
        svhypot = root_ss(tx, ty)
        w[col] = svhypot
        if svhypot != 0.0:
            cosine = tx / svhypot
            sine = ty / svhypot
        # qr_mrot
        for row in range(rows):
            p = row * cols + col
            xm = m[p]
            ym = m[p + 1]
            m[p] = xm * cosine + ym * sine
            m[p + 1] = ym * cosine - xm * sine
        wk = cosine * x + sine * y
        ww = cosine * y - sine * x
    work[low] = 0.0
    work[high] = wk
    w[high] = ww


@njit(cache=True, error_model="numpy")
def svdcmp(a, rows, cols, u, w, v, work, state):
    """Decompose a (kept intact; the U factor goes to u), as svdcmp() with save_a."""
    for i in range(rows * cols):
        u[i] = a[i]
    m = u

    _bidiag(m, rows, cols, w, work, state)
    _right(m, cols, v, work)
    _left(m, rows, cols, w)
    norm = state[0]

    for sval in range(cols - 1, -1, -1):
        for _ in range(50):
            split = sval + 1
            while True:
                split -= 1
                if split == 0:
                    break
                if norm + abs(work[split]) == norm:
                    break
                if norm + abs(w[split - 1]) == norm:
                    _cancel(split, sval, m, rows, cols, w, work, norm)
                    break
            if split == sval:
                if w[sval] < 0.0:
                    w[sval] = -w[sval]
                    for i in range(cols):
                        v[i * cols + sval] = -v[i * cols + sval]
                break
            _qr(split, sval, m, rows, cols, w, v, work)


@njit(cache=True, error_model="numpy")
def backsub(limit, rows, cols, u, w, v, b, work, soln):
    """Least-squares solution of a x = b from the decomposition."""
    wmax = -1.e40
    for i in range(cols):
        if i == 0 or w[i] > wmax:
            wmax = w[i]
    limit = limit * wmax + 1.e-60

    for i in range(cols):
        s = 0.0
        if w[i] > limit:
            for j in range(rows):
                s += u[j * cols + i] * b[j]
            s /= w[i]
        work[i] = s

    for i in range(cols):
        s = 0.0
        for j in range(cols):
            s += v[i * cols + j] * work[j]
        soln[i] = s
