"""Python port of Timothy Masters' MULT multiple-market indicator program.

The output of compute()/the CLI is byte-identical to MULT.EXE's OUTVARS.TXT.
Shared pieces (sorting, statistics, script-line handling, market-file reading)
come from the pysingle package.
"""

from pysingle.market import Market, MarketDataError
from pysingle.script import ScriptError, VarSpec
from .api import Result, compute, load_markets, write_outvars
from .indicators import VarResult, comp_var
from .markets import Merged, merge, parse_market_list, read_market_list
from .script import KEYWORDS, LookbackError, parse_script

__all__ = ["compute", "Result", "load_markets", "write_outvars", "comp_var", "VarResult",
           "Market", "MarketDataError", "Merged", "merge", "parse_market_list",
           "read_market_list", "parse_script", "ScriptError", "LookbackError", "VarSpec",
           "KEYWORDS"]
