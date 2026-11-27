"""Variable-script parser for MULT (the script loop of MULT.CPP).

The line handling (case folding, comments, the empty line that ends the
script, prefix matching of keywords, atof parameters with clamping) is the
same as SINGLE's and is shared with pysingle.script.  What MULT adds:
  * its own keywords and bounds (several upper bounds are the number of markets);
  * the lookback checks: MAHAL needs lookback >= n_markets + 10, and every
    ABS/COHERENCE/JANUS variable needs lookback >= n_markets.  The C++ aborts
    with the messages reproduced in LookbackError.

Unlike the C++, which only finds a bad line when it reaches it (after
computing every variable above it), the whole script is checked first.
"""

from pysingle.script import (MAX_NAME_LENGTH, ScriptError, VarSpec, c_atof,  # noqa: F401
                             fgets_lines, parse_with_table)
from . import indicators as I

_TAIL = "\n      and preferably a lot more.  Aborting."


class LookbackError(ScriptError):
    """The lookback is too short for the number of markets (C++ message)."""


def _keyword_table(n_cases, n_markets):
    """(keyword, var_num, bounds, check) in the exact order MULT.CPP tests them.

    check is None, "MAHAL", or the label used in the abort message.
    """
    h = float(n_cases // 2)      # C: n_cases/2 (integer division)
    nm = float(n_markets)
    two = [(2.0, h), (1.0, h)]
    one = [(2.0, h)]
    delta3 = [(2.0, h), (0.0, h), (1.0, h)]
    jm = [(2.0, h), (1.0, nm)]
    j0 = [(2.0, h), (0.0, nm)]
    js = [(2.0, h), (0.0, h)]
    t = [
        ("TREND RANK", I.VAR_TREND_RANK, two, None),
        ("CMMA RANK", I.VAR_CMMA_RANK, two, None),
        ("TREND MEDIAN", I.VAR_TREND_MEDIAN, two, None),
        ("CMMA MEDIAN", I.VAR_CMMA_MEDIAN, two, None),
        ("TREND RANGE", I.VAR_TREND_RANGE, two, None),
        ("CMMA RANGE", I.VAR_CMMA_RANGE, two, None),
        ("TREND IQR", I.VAR_TREND_IQR, two, None),
        ("CMMA IQR", I.VAR_CMMA_IQR, two, None),
        ("TREND CLUMP", I.VAR_TREND_CLUMP, two, None),
        ("CMMA CLUMP", I.VAR_CMMA_CLUMP, two, None),
        ("MAHAL", I.VAR_MAHAL, [(2.0, h), (0.0, h)], "MAHAL"),
        ("ABS RATIO", I.VAR_ABS_RATIO, [(2.0, h), (0.0, 1.0)], "ABS RATIO"),
        ("ABS SHIFT", I.VAR_ABS_SHIFT, [(2.0, h), (0.0, 1.0), (0.0, h), (0.0, h)], "ABS SHIFT"),
        ("COHERENCE", I.VAR_COHERENCE, one, "COHERENCE"),
        ("DELTA COHERENCE", I.VAR_DELTA_COHERENCE, [(2.0, h), (0.0, h)], "DELTA COHERENCE"),
        ("JANUS INDEX MARKET", I.VAR_JANUS_INDEX_MARKET, one, "JANUS"),
        ("JANUS INDEX DOM", I.VAR_JANUS_INDEX_DOM, one, "JANUS"),
        ("JANUS RAW RS", I.VAR_JANUS_RAW_RS, jm, "JANUS"),
        ("JANUS FRACTILE RS", I.VAR_JANUS_FRACTILE_RS, jm, "JANUS"),
        ("JANUS DELTA FRACTILE RS", I.VAR_JANUS_DELTA_FRACTILE_RS, delta3, "JANUS"),
        ("JANUS RSS", I.VAR_JANUS_RSS, js, "JANUS"),
        ("JANUS DELTA RSS", I.VAR_JANUS_DELTA_RSS, js, "JANUS"),
        ("JANUS DOM", I.VAR_JANUS_DOM, j0, "JANUS"),
        ("JANUS DOE", I.VAR_JANUS_DOE, j0, "JANUS"),
        ("JANUS RAW RM", I.VAR_JANUS_RAW_RM, jm, "JANUS"),
        ("JANUS FRACTILE RM", I.VAR_JANUS_FRACTILE_RM, jm, "JANUS"),
        ("JANUS DELTA FRACTILE RM", I.VAR_JANUS_DELTA_FRACTILE_RM, delta3, "JANUS"),
        ("JANUS RS LEADER EQUITY", I.VAR_JANUS_RS_LEADER_EQUITY, one, "JANUS"),
        ("JANUS RS LAGGARD EQUITY", I.VAR_JANUS_RS_LAGGARD_EQUITY, one, "JANUS"),
        ("JANUS RS LEADER ADVANTAGE", I.VAR_JANUS_RS_LEADER_ADVANTAGE, one, "JANUS"),
        ("JANUS RS LAGGARD ADVANTAGE", I.VAR_JANUS_RS_LAGGARD_ADVANTAGE, one, "JANUS"),
        ("JANUS RS PS", I.VAR_JANUS_RS_PS, one, "JANUS"),
        ("JANUS RM LEADER EQUITY", I.VAR_JANUS_RM_LEADER_EQUITY, one, "JANUS"),
        ("JANUS RM LAGGARD EQUITY", I.VAR_JANUS_RM_LAGGARD_EQUITY, one, "JANUS"),
        ("JANUS RM LEADER ADVANTAGE", I.VAR_JANUS_RM_LEADER_ADVANTAGE, one, "JANUS"),
        ("JANUS RM LAGGARD ADVANTAGE", I.VAR_JANUS_RM_LAGGARD_ADVANTAGE, one, "JANUS"),
        ("JANUS RM PS", I.VAR_JANUS_RM_PS, one, "JANUS"),
        ("JANUS CMA OOS", I.VAR_JANUS_CMA_OOS, one, "JANUS"),
        ("JANUS LEADER CMA OOS", I.VAR_JANUS_LEADER_CMA_OOS, one, "JANUS"),
        ("JANUS OOS AVG", I.VAR_JANUS_OOS_AVG, one, "JANUS"),
    ]
    return t


KEYWORDS = [k for k, _, _, _ in _keyword_table(1000, 10)]


def parse_script(text, n_cases, n_markets):
    """Parse a MULT script.  Bounds depend on the merged number of cases and
    the number of markets.  Returns a list of VarSpec; raises ScriptError
    (LookbackError for a too-short lookback) with the C++ message."""
    full = _keyword_table(n_cases, n_markets)
    checks = {var_num: check for _, var_num, _, check in full}
    table = [(k, v, b) for k, v, b, _ in full]

    def fixup(var_num, params):
        check = checks[var_num]
        if check == "MAHAL":
            if params[0] < n_markets + 10:
                raise LookbackError("MAHAL requires lookback at least 10 greater than "
                                    "number of markets" + _TAIL)
        elif check is not None and params[0] < n_markets:
            raise LookbackError(f"{check} requires lookback at least the number of markets"
                                + _TAIL)

    return parse_with_table(text, table, fixup)
