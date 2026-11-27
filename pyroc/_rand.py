"""Masters' RAND_KNUTH generator and unifrand_fast() from RAND32.CPP, ported
exactly (the MCPT shuffle in ROC.CPP uses unifrand_fast).

The C++ keeps the generator state in statics and never seeds it, so every
ROC run starts from seed 1.  Here the state is an explicit array:
state[0:55] is KNUTH_table, state[55] is `next`, state[56] is `nextp`.
"""

import numpy as np
from numba import njit

_M = 1000000000


@njit(cache=True, error_model="numpy")
def knuth_init(seed, state):
    """The initialization branch of RAND_KNUTH() for KNUTH_seed1 = seed."""
    output = seed % _M
    state[54] = output
    k = 1
    for i in range(1, 55):
        index = (21 * i) % 55 - 1
        state[index] = k
        k = output - k
        if k < 0:
            k += _M
        output = state[index]
    for _ in range(4):
        for i in range(55):
            state[i] -= state[(i + 31) % 55]
            if state[i] < 0:
                state[i] += _M
    state[55] = 0
    state[56] = 31


@njit(cache=True, error_model="numpy")
def rand_knuth(state):
    nxt = state[55]
    nxtp = state[56]
    output = state[nxt] - state[nxtp]
    if output < 0:
        output += _M
    state[nxt] = output
    state[55] = (nxt + 1) % 55
    state[56] = (nxtp + 1) % 55
    return output


@njit(cache=True, error_model="numpy")
def unifrand_fast(state):
    return rand_knuth(state) / 1000000000.0


@njit(cache=True, error_model="numpy")
def fast_unif(iparam):
    """fast_unif() from RAND32.CPP: Park-Miller minimal standard with Schrage's
    method.  The C++ updates *iparam in place; here the new seed is returned
    with the uniform: (u, new_iparam).  C integer division truncates toward
    zero, which matters only for a negative seed."""
    k = -((-iparam) // 127773) if iparam < 0 else iparam // 127773
    iparam = 16807 * (iparam - k * 127773) - 2836 * k
    if iparam < 0:
        iparam += 2147483647
    return iparam / 2147483647.0, iparam


def new_state(seed=1):
    state = np.zeros(57, dtype=np.int64)
    knuth_init(seed, state)
    return state
