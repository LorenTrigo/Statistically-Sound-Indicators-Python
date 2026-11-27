"""Python port of Timothy Masters' PAIRED paired-market indicator program.

The output of compute()/the CLI is byte-identical to PAIRED.EXE's OUTVARS.TXT.
Shared pieces come from pysingle (sorting, statistics, script lines, market
files) and pymult (TREND/CMMA).
"""

from pysingle.market import Market, MarketDataError
from pysingle.script import ScriptError, VarSpec
from .api import Pair, Result, compute, load_pair, merge_pair
from .indicators import VarResult, comp_var, spearman
from .script import KEYWORDS, parse_script

__all__ = ["compute", "Result", "Pair", "load_pair", "merge_pair", "comp_var", "VarResult",
           "spearman", "Market", "MarketDataError", "parse_script", "ScriptError", "VarSpec",
           "KEYWORDS"]
