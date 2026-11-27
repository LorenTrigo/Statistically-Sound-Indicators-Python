"""Python port of Timothy Masters' SINGLE program (single-market indicators).

Library use:
    import pysingle
    res = pysingle.compute("OEX_FutRet.csv", open("C_PROGRAMS/MISC/SINGLE_DEMO.TXT").read())
    res.outvars, res.values, res.summary

Command line:
    python -m pysingle MarketFile ScriptFile [-o OUTVARS.TXT]
"""

from .api import Result, compute, write_outvars
from .indicators import VarResult, comp_var
from .market import Market, MarketDataError, read_market
from .script import KEYWORDS, ScriptError, VarSpec, parse_script

__all__ = ["compute", "Result", "write_outvars", "comp_var", "VarResult",
           "Market", "MarketDataError", "read_market", "parse_script",
           "VarSpec", "ScriptError", "KEYWORDS"]
