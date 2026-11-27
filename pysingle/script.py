"""Variable-script parser, ported from the script loop in SINGLE.CPP.

Script lines look like   NAME: KEYWORD WORDS p1 p2 ...   ; comment

C quirks that are reproduced on purpose:
  * the whole line is upper-cased first, so names and keywords are case-insensitive;
  * a completely empty line (just a newline) ENDS the script;
  * a line is skipped only if it is shorter than 2 characters after removing a
    ';' comment, so a comment must start in column 1 or 2: "   ; note" leaves
    "   ", which is then rejected as "Invalid variable ()";
  * keywords are matched as prefixes, in the C++ order (so "RSI" also matches
    "RSIXYZ 20");
  * parameters are read with C atof() semantics (leading number, else 0) and
    clamped to per-keyword bounds; missing parameters become 0 and are then
    clamped up to the lower bound;
  * lines longer than 255 characters are split the way fgets(line, 256, fp) does.
"""

import re
from dataclasses import dataclass

from . import indicators as I

MAX_NAME_LENGTH = 15


class ScriptError(Exception):
    """Raised for an invalid script; the message matches the C++ one."""


@dataclass(frozen=True)
class VarSpec:
    name: str
    var_num: int
    keyword: str
    params: tuple  # (p1, p2, p3, p4), clamped floats, as passed to comp_var


_ATOF_RE = re.compile(
    r"[ \t\n\v\f\r]*([+-]?(?:"
    r"0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?"
    r"|(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    r"|inf(?:inity)?|nan(?:\([0-9A-Za-z_]*\))?"
    r"))", re.IGNORECASE)


def c_atof(s):
    """C atof(): parse the longest numeric prefix after leading white space, else 0.0."""
    m = _ATOF_RE.match(s)
    if not m:
        return 0.0
    tok = m.group(1)
    low = tok.lower().lstrip("+-")
    if low.startswith("0x"):
        sign = -1.0 if tok.startswith("-") else 1.0
        return sign * float.fromhex(low)
    if low.startswith("nan"):
        return float("nan")
    return float(tok)


def c_atoi(s):
    """C atoi(): leading white space, optional sign, digits."""
    m = re.match(r"[ \t\n\v\f\r]*([+-]?[0-9]+)", s)
    return int(m.group(1)) if m else 0


def fgets_lines(text, size=256):
    """Yield lines as successive fgets(buf, size, fp) calls would return them."""
    limit = size - 1
    # Split on '\n' only (not on every character str.splitlines treats as a break)
    for line in re.findall(r"[^\n]*\n|[^\n]+$", text):
        while len(line) > limit:
            yield line[:limit]
            line = line[limit:]
        yield line


def _isgraph(ch):
    return "!" <= ch <= "~"


def _get_params(lptr, bounds):
    """get_1_param .. get_4_params.  bounds = [(lower, upper), ...]."""
    vals = []
    pos = 0
    for k, (lower, upper) in enumerate(bounds):
        if k > 0:
            while pos < len(lptr) and _isgraph(lptr[pos]):
                pos += 1
        while pos < len(lptr) and lptr[pos] in " \t":
            pos += 1
        v = c_atof(lptr[pos:])
        if v < lower:
            v = lower
        if v > upper:
            v = upper
        vals.append(v)
    return vals


def _keyword_table(nprices):
    """(keyword, var_num, bounds) in the exact order SINGLE.CPP tests them."""
    h = float(nprices // 2)      # C: nprices/2 (integer division)
    hf = nprices / 2.0           # C: nprices/2.0 (FTI only)
    fti = [(2.0, hf)] * 4
    return [
        ("RSI", I.VAR_RSI, [(2.0, h)]),
        ("DETRENDED RSI", I.VAR_DETRENDED_RSI, [(2.0, h), (3.0, h), (3.0, h)]),
        ("STOCHASTIC", I.VAR_STOCHASTIC, [(1.0, h), (0.0, 2.0)]),
        ("STOCHRSI", I.VAR_STOCHASTIC_RSI, [(1.0, h), (1.0, h), (0.0, h)]),
        ("MA DIFFERENCE", I.VAR_MA_DIFF, [(1.0, h), (1.0, h), (0.0, h)]),
        ("MACD", I.VAR_MACD, [(1.0, h), (1.0, h), (0.0, h)]),
        ("PPO", I.VAR_PPO, [(1.0, h), (1.0, h), (0.0, h)]),
        ("LINEAR TREND", I.VAR_LINEAR_TREND, [(2.0, h), (2.0, h)]),
        ("QUADRATIC TREND", I.VAR_QUADRATIC_TREND, [(3.0, h), (2.0, h)]),
        ("CUBIC TREND", I.VAR_CUBIC_TREND, [(4.0, h), (2.0, h)]),
        ("PRICE INTENSITY", I.VAR_PRICE_INTENSITY, [(0.0, h)]),
        ("ADX", I.VAR_ADX, [(1.0, h)]),
        ("AROON UP", I.VAR_AROON_UP, [(1.0, h)]),
        ("AROON DOWN", I.VAR_AROON_DOWN, [(1.0, h)]),
        ("AROON DIFF", I.VAR_AROON_DIFF, [(1.0, h)]),
        ("CLOSE MINUS MOVING AVERAGE", I.VAR_CLOSE_MINUS_MA, [(1.0, h), (2.0, h)]),
        ("LINEAR DEVIATION", I.VAR_LINEAR_DEVIATION, [(3.0, h)]),
        ("QUADRATIC DEVIATION", I.VAR_QUADRATIC_DEVIATION, [(4.0, h)]),
        ("CUBIC DEVIATION", I.VAR_CUBIC_DEVIATION, [(5.0, h)]),
        ("PRICE CHANGE OSCILLATOR", I.VAR_PRICE_CHANGE_OSCILLATOR, [(2.0, h), (2.0, 999999.0)]),
        ("PRICE VARIANCE RATIO", I.VAR_PRICE_VARIANCE_RATIO, [(2.0, h), (2.0, 999999.0)]),
        ("CHANGE VARIANCE RATIO", I.VAR_CHANGE_VARIANCE_RATIO, [(2.0, h), (2.0, 999999.0)]),
        ("INTRADAY INTENSITY", I.VAR_INTRADAY_INTENSITY, [(1.0, h), (0.0, h)]),
        ("MONEY FLOW", I.VAR_MONEY_FLOW, [(1.0, h)]),
        ("REACTIVITY", I.VAR_REACTIVITY, [(1.0, h), (1.0, 32.0)]),
        ("PRICE VOLUME FIT", I.VAR_PRICE_VOLUME_FIT, [(3.0, h)]),
        ("VOLUME WEIGHTED MA RATIO", I.VAR_VOLUME_WEIGHTED_MA_RATIO, [(2.0, h)]),
        ("NORMALIZED ON BALANCE VOLUME", I.VAR_NORMALIZED_ON_BALANCE_VOLUME, [(2.0, h)]),
        ("DELTA ON BALANCE VOLUME", I.VAR_DELTA_ON_BALANCE_VOLUME, [(2.0, h), (1.0, h)]),
        ("NORMALIZED POSITIVE VOLUME INDEX", I.VAR_NORMALIZED_POSITIVE_VOLUME_INDEX, [(2.0, h)]),
        ("NORMALIZED NEGATIVE VOLUME INDEX", I.VAR_NORMALIZED_NEGATIVE_VOLUME_INDEX, [(2.0, h)]),
        ("VOLUME MOMENTUM", I.VAR_VOLUME_MOMENTUM, [(2.0, h), (2.0, 999999.0)]),
        ("ENTROPY", I.VAR_ENTROPY, [(1.0, 10.0), (2.0, 999999.0)]),
        ("MUTUAL INFORMATION", I.VAR_MUTUAL_INFORMATION, [(1.0, 10.0), (2.0, 999999.0)]),
        ("FTI LOWPASS", I.VAR_FTI_LOWPASS, fti),
        ("FTI BEST WIDTH", I.VAR_FTI_BEST_WIDTH, fti),
        ("FTI BEST PERIOD", I.VAR_FTI_BEST_PERIOD, fti),
        ("FTI BEST FTI", I.VAR_FTI_BEST_FTI, fti),
    ]


KEYWORDS = [k for k, _, _ in _keyword_table(1000)]


def parse_script(text, nprices):
    """Parse a whole script.  `nprices` sets the parameter clamping bounds.

    Returns a list of VarSpec.  Raises ScriptError with the C++ message.
    """
    def fixup(var_num, params):
        if var_num == I.VAR_DETRENDED_RSI and params[1] < params[0] + 1.0:
            params[1] = params[0] + 1.0

    return parse_with_table(text, _keyword_table(nprices), fixup)


def parse_with_table(text, table, fixup=None):
    """The script loop shared by the SINGLE and MULT parsers.

    table: [(keyword, var_num, bounds), ...] in the C++ test order.
    fixup(var_num, params): optional hook run after the parameters are read; it
        may adjust params (a 4-element list) in place or raise ScriptError.
    """
    specs = []
    names = set()
    params = [0.0, 0.0, 0.0, 0.0]  # Like the C++ locals, these carry over between lines

    for line_num, line in enumerate(fgets_lines(text), start=1):
        if len(line) < 2:          # Empty line ends the script, as in the C++
            break

        line = line.upper()
        semi = line.find(";")
        if semi >= 0:
            line = line[:semi]
        if len(line) < 2:
            continue

        pos = 0
        while pos < len(line) and line[pos] in " \t":
            pos += 1
        start = pos
        while pos < len(line) and line[pos] not in " \t:":
            pos += 1
            if pos - start > MAX_NAME_LENGTH:
                raise ScriptError(
                    f"User name longer than {MAX_NAME_LENGTH} characters in line {line_num}")
        user_name = line[start:pos]
        if user_name in names:
            raise ScriptError(f"User name {user_name} duplicated in line {line_num}")

        while pos < len(line) and line[pos] in " \t:":
            pos += 1
        lptr = line[pos:]

        for keyword, var_num, bounds in table:
            if lptr.startswith(keyword):
                vals = _get_params(lptr[len(keyword):], bounds)
                params[:len(vals)] = vals
                if fixup is not None:
                    fixup(var_num, params)
                break
        else:
            raise ScriptError(f"Invalid variable ({lptr.rstrip(chr(10))})")

        names.add(user_name)
        specs.append(VarSpec(user_name, var_num, keyword, tuple(params)))

    return specs
