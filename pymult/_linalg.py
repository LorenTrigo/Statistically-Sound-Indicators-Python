"""Eigenvalues of a real symmetric matrix (EVEC_RS.CPP) and matrix inversion by
LU decomposition (INVERT.CPP), ported line by line.

Matrices are flat, row-major float64 arrays with column dimension n, exactly
as in the C++.  numpy.linalg is deliberately NOT used: LAPACK gives slightly
different bits, and the coherence/absorption indicators of near-singular
correlation matrices are sensitive to them.
"""

import math

from numba import njit


@njit(cache=True, error_model="numpy")
def evec_rs(mat_in, n, find_vec, vect, evals, workv):
    """Householder tridiagonalization plus QL.  Uses the lower triangle of mat_in.

    Eigenvalues are returned in evals in decreasing order.  Returns the number
    of eigenvalues that failed to converge (virtually always 0).
    """
    compzero = 1.e-16
    eps = 1.e-12

    for i in range(n):
        for j in range(i + 1):
            vect[i * n + j] = mat_in[i * n + j]

    for irow in range(n - 1, 0, -1):
        irowm1 = irow - 1
        h = 0.0
        scale = 0.0
        for i in range(irowm1 + 1):
            scale += abs(vect[irow * n + i])
        if scale < compzero or irow == 1:
            workv[irow] = vect[irow * n + irowm1]
        else:
            for i in range(irowm1 + 1):
                x = vect[irow * n + i] / scale
                vect[irow * n + i] = x
                h += x * x
            f = vect[irow * n + irowm1]
            g = -math.sqrt(h) if f > 0 else math.sqrt(h)
            workv[irow] = g * scale

            h -= f * g
            vect[irow * n + irowm1] = f - g

            f = 0.0
            for j in range(irowm1 + 1):
                if find_vec:
                    vect[j * n + irow] = vect[irow * n + j] / h
                g = 0.0
                for k in range(j + 1):
                    g += vect[j * n + k] * vect[irow * n + k]
                if j < irowm1:
                    for k in range(j + 1, irowm1 + 1):
                        g += vect[k * n + j] * vect[irow * n + k]
                workv[j] = g / h
                f += workv[j] * vect[irow * n + j]

            hh = f / (h + h)
            for j in range(irowm1 + 1):
                f = vect[irow * n + j]
                g = workv[j] - hh * f
                workv[j] = g
                for k in range(j + 1):
                    vect[j * n + k] -= f * workv[k] + g * vect[irow * n + k]

        evals[irow] = h

    workv[0] = 0.0
    if find_vec:
        evals[0] = 0.0
        for irow in range(n):
            irowm1 = irow - 1
            if abs(evals[irow]) > compzero:
                for j in range(irowm1 + 1):
                    g = 0.0
                    for k in range(irowm1 + 1):
                        g += vect[irow * n + k] * vect[k * n + j]
                    for k in range(irowm1 + 1):
                        vect[k * n + j] -= g * vect[k * n + irow]
            evals[irow] = vect[irow * n + irow]
            vect[irow * n + irow] = 1.
            for j in range(irowm1 + 1):
                vect[irow * n + j] = 0.0
                vect[j * n + irow] = 0.0
    else:
        for irow in range(n):
            evals[irow] = vect[irow * n + irow]

    if n == 1:
        return 0

    for i in range(1, n):
        workv[i - 1] = workv[i]
    workv[n - 1] = 0.0

    shift = 0.0
    b = 0.0
    for ival in range(n):
        iercnt = 0
        h = eps * (abs(evals[ival]) + abs(workv[ival]))
        h = h if h > compzero else compzero
        b = b if b > h else h
        msplit = ival
        while msplit < n:
            if abs(workv[msplit]) <= b:
                break
            msplit += 1

        if msplit > ival:
            while True:
                if iercnt > 100:
                    return n - ival
                iercnt += 1
                ivalp1 = ival + 1
                g = evals[ival]
                p = (evals[ivalp1] - g) / (2. * workv[ival])
                r = math.sqrt(p * p + 1.0)
                evals[ival] = workv[ival] / (p + (r if p > 0 else -r))

                h = g - evals[ival]
                for i in range(ivalp1, n):
                    evals[i] -= h
                shift += h
                p = evals[msplit]
                cosine = 1.0
                sine = 0.0
                for i in range(msplit - 1, ival - 1, -1):
                    g = cosine * workv[i]
                    h = cosine * p
                    if abs(p) >= abs(workv[i]):
                        cosine = workv[i] / p
                        r = math.sqrt(cosine * cosine + 1.0)
                        workv[i + 1] = sine * p * r
                        sine = cosine / r
                        cosine = 1.0 / r
                    else:
                        cosine = p / workv[i]
                        r = math.sqrt(cosine * cosine + 1.0)
                        workv[i + 1] = sine * workv[i] * r
                        sine = 1.0 / r
                        cosine = cosine * sine
                    p = cosine * evals[i] - sine * g
                    evals[i + 1] = h + sine * (cosine * g + sine * evals[i])
                    if find_vec:
                        for k in range(n):
                            base = k * n + i
                            h = vect[base + 1]
                            vect[base + 1] = sine * vect[base] + cosine * h
                            vect[base] = cosine * vect[base] - sine * h
                evals[ival] = cosine * p
                workv[ival] = sine * p
                if not (abs(workv[ival]) > b):
                    break
        evals[ival] += shift

    for i in range(1, n):
        im1 = i - 1
        ibig = im1
        big = evals[im1]
        for j in range(i, n):
            x = evals[j]
            if x > big:
                big = x
                ibig = j
        if ibig != im1:
            evals[ibig] = evals[im1]
            evals[im1] = big
            if find_vec:
                for j in range(n):
                    x = vect[j * n + im1]
                    p = vect[j * n + ibig]
                    vect[j * n + im1] = p
                    vect[j * n + ibig] = x

    if find_vec:
        for i in range(n):
            k = 0
            for j in range(n):
                if vect[j * n + i] < 0.:
                    k += 1
            if 2 * k > n:
                for j in range(n):
                    vect[j * n + i] *= -1.
    return 0


@njit(cache=True, error_model="numpy")
def lu_decomp(n, mat_in, mat_out, dim, det, pivot, equil):
    """Crout LU decomposition (LUdecomp with digits=0, the only use in MULT).

    det is a 1-element array.  Returns 0 if OK, 2 if singular.
    """
    rn = float(n)
    biggest = 0.0
    det[0] = 1.0
    rmax = 0

    for row in range(n):
        big = 0.0
        for c in range(n):
            fptemp = mat_in[row * dim + c]
            mat_out[row * dim + c] = fptemp
            fptemp = abs(fptemp)
            if fptemp > big:
                big = fptemp
        if big < 1.0e-90:
            det[0] = 0.0
            return 2
        if big > biggest:
            biggest = big
        equil[row] = 1.0 / big

    for col in range(n):
        # Rows of U strictly above the diagonal
        for row in range(col):
            s = mat_out[row * dim + col]
            if row:
                for inner in range(row):
                    s -= mat_out[row * dim + inner] * mat_out[inner * dim + col]
                mat_out[row * dim + col] = s

        # Diagonal of U and L below it
        p = 0.0
        for row in range(col, n):
            s = mat_out[row * dim + col]
            if col:
                for inner in range(col):
                    s -= mat_out[row * dim + inner] * mat_out[inner * dim + col]
                mat_out[row * dim + col] = s
            q = equil[row] * abs(s)
            if q > p:
                p = q
                rmax = row

        if (rn + p) == rn:
            det[0] = 0.0
            return 2

        if rmax != col:
            det[0] = -det[0]
            for c in range(n):
                fptemp = mat_out[rmax * dim + c]
                mat_out[rmax * dim + c] = mat_out[col * dim + c]
                mat_out[col * dim + c] = fptemp
            equil[rmax] = equil[col]

        pivot[col] = rmax
        fptemp = mat_out[col * dim + col]
        det[0] *= fptemp
        for row in range(col + 1, n):
            mat_out[row * dim + col] /= fptemp

    return 0


@njit(cache=True, error_model="numpy")
def elim(n, lu, dim, rhs, pivot, x):
    """Forward and back substitution after lu_decomp."""
    for i in range(n):
        x[i] = rhs[i]

    iw = -1
    for row in range(n):
        ip = pivot[row]
        s = x[ip]
        x[ip] = x[row]
        if iw >= 0:
            for c in range(iw, row):
                s -= lu[row * dim + c] * x[c]
        elif abs(s) > 1.e-90:
            iw = row
        x[row] = s

    for row in range(n - 1, -1, -1):
        s = x[row]
        for c in range(row + 1, n):
            s -= lu[row * dim + c] * x[c]
        x[row] = s / lu[row * dim + row]


@njit(cache=True, error_model="numpy")
def invert(n, x, xinv, det, rwork, iwork):
    """Invert the n by n matrix x into xinv.  Returns 1 if singular, else 0.

    rwork must hold n*n + 2*n doubles, iwork n ints, det 1 double.
    """
    lu = rwork[:n * n]
    equil = rwork[n * n:n * n + n]
    soln = rwork[n * n + n:n * n + 2 * n]

    if lu_decomp(n, x, lu, n, det, iwork, equil):
        return 1

    for i in range(n):
        for j in range(n):
            equil[j] = 0.0
        equil[i] = 1.0
        elim(n, lu, n, equil, iwork, soln)
        for j in range(n):
            xinv[j * n + i] = soln[j]
    return 0
