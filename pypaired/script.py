"""Variable-script parser for PAIRED (the script loop of PAIRED.CPP).

Line handling is shared with SINGLE and MULT (pysingle.script.parse_with_table).
PAIRED adds its keyword table and one check: (LOG) PURIFY needs at least one
non-zero predictor lookback.  Unlike the C++, the whole script is checked
before anything is computed.
"""

from pysingle.script import (MAX_NAME_LENGTH, ScriptError, VarSpec,  # noqa: F401
                             parse_with_table)
from . import indicators as I


def _keyword_table(nprices):
    """(keyword, var_num, bounds) in the exact order PAIRED.CPP tests them."""
    h = float(nprices // 2)      # C: nprices/2 (integer division)
    pur = [(3.0, h), (0.0, h), (0.0, h), (0.0, h)]
    return [
        ("CORRELATION", I.VAR_CORRELATION, [(2.0, h)]),
        ("DELTA CORRELATION", I.VAR_DELTA_CORRELATION, [(2.0, h), (1.0, h)]),
        ("DEVIATION", I.VAR_DEVIATION, [(2.0, h), (1.0, h)]),
        ("PURIFY", I.VAR_PURIFY, pur),
        ("LOG PURIFY", I.VAR_LOG_PURIFY, pur),
        ("TREND DIFF", I.VAR_TREND_DIFF, [(2.0, h), (1.0, h)]),
        ("CMMA DIFF", I.VAR_CMMA_DIFF, [(2.0, h), (1.0, h)]),
    ]


KEYWORDS = [k for k, _, _ in _keyword_table(1000)]


def _fixup(var_num, params):
    if var_num in (I.VAR_PURIFY, I.VAR_LOG_PURIFY):
        if params[1] <= 0.0 and params[2] <= 0.0 and params[3] <= 0.0:
            raise ScriptError("ERROR... PURIFY cannot have all lookbacks zero")


def parse_script(text, nprices):
    """Parse a PAIRED script; bounds depend on the number of merged dates.
    Returns a list of VarSpec; raises ScriptError with the C++ message."""
    return parse_with_table(text, _keyword_table(nprices), _fixup)
