# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Timothy Masters' C++ source for computing and evaluating technical indicators for financial market prediction (the code of his book *Statistically Sound Indicators for Financial Market Prediction*). It is not a git repo and has no build system, tests, or linter. The C++ is in `C_PROGRAMS/`; each folder in it is a **separate, self-contained console program**:

| Folder | Program / entry point | Command line |
|---|---|---|
| `C_PROGRAMS/Single/` | `SINGLE.CPP`: indicators for one market | `SINGLE MarketFile ScriptFile` |
| `C_PROGRAMS/Paired/` | `PAIRED.CPP`: indicators that use two markets (correlation, purify, trend/CMMA diff) | `PAIRED Market1File Market2File ScriptFile` |
| `C_PROGRAMS/Mult/` | `MULT.CPP`: indicators across many markets (trend/CMMA rank, median, IQR, clump, Mahalanobis, absorption, coherence, JANUS) | `MULT MarketListFile ScriptFile` |
| `C_PROGRAMS/ROC/` | `ROC.CPP`: indicator-to-target ROC table, optimal thresholds, Monte Carlo permutation test (MCPT) | `ROC MarketFile SignalFile` |
| `C_PROGRAMS/MISC/` | Standalone routines with no `main` (`BREAK_MEAN.CPP` break-in-mean stationarity test, `PART.CPP` tie-aware partitioning) plus sample scripts `*_DEMO.TXT` | — |

The `py3.11_AI_EXTENDED*.yml` files are conda environment exports. They are the target environment for the Python ports of SINGLE, MULT, PAIRED and ROC (`pysingle/`, `pymult/`, `pypaired/` and `pyroc/`, see below). The C++ code doesn't use them.

## Python port of SINGLE (`pysingle/`)

An exact port of `Single/`. Its output must stay **byte-identical** to the C++ `OUTVARS.TXT`. The conda env is at `C:\Users\Vincenzo\anaconda3\envs\py3.11_AI_EXTENDED` (numpy, numba, pandas; it has no pytest, so the tests use `unittest`).

```
python -m pysingle DATA_SINGLE\OEX_FutRet.csv DATA_SINGLE\SINGLE_DEMO.TXT [-o OUTVARS.TXT]   # CLI, run from the project root
python -m unittest -v tests.test_pysingle      # all tests (about 20 s); inputs are copies in tests/data
python -m unittest tests.test_pysingle.TestAgainstCpp.test_demo_outvars   # one test
```

- **How files map:** `_numerics.py` holds the STATS/LEGENDRE/QSORTD helpers plus `atr`/`variance`. `_fti.py` is FTI.CPP, `_inform.py` is INFORM.CPP and `summary.py` is TESTS.CPP. `indicators.py` holds COMP_VAR.CPP: one numba kernel per indicator family, plus the `comp_var` dispatcher. `script.py` is the script parser in SINGLE.CPP. `market.py` reads Masters' text format exactly as the C++ does, and also reads CSV and DataFrames. `api.py` provides `compute()`, the `Result` object and `write_outvars`. `cli.py` prints the C++ console output.
- **Rules for staying exact:**
  - Keep the C++ order of floating-point operations.
  - Use Masters' own `normal_cdf`/`lgamma`/`ibeta`/`igamma`, never scipy or ta-lib.
  - Every `@njit` must have `error_model="numpy"`, so that division by zero gives inf/NaN as in C. `legendre_3(2)` depends on this.
  - Port `qsortdsi` exactly. It is unstable, and FTI's tie order depends on it.
  - Read CSV with `float_precision="round_trip"`.
- **C++ quirks kept on purpose** (they are tested):
  - An empty script line ends the script.
  - A comment-only line is skipped only when `;` is in column 1 or 2.
  - Keywords match by prefix, in the C++ order.
  - Parameters are read with `atof` semantics and then clamped.
- **Rebuilding the C++ reference:** `reference/build.bat` compiles `C_PROGRAMS/Single/*.CPP` with VS 2022 Build Tools and force-includes `reference/nopause.h` to disable `_getch`. `reference/csv_to_masters.py` converts the CSV to `reference/OEX.TXT`. The test fixtures in `tests/data/ref_*` came from those runs.

## Python port of MULT (`pymult/`)

An exact port of `Mult/`, built the same way and on top of `pysingle`. Its `OUTVARS.TXT` must stay **byte-identical** to the C++. Run it from the project root, because the paths in `DATA_MULTI\MarketListNames.txt` are relative to the current directory:

```
python -m pymult DATA_MULTI\MarketListNames.txt DATA_MULTI\MULT_DEMO2.TXT [-o OUTVARS.TXT]
python -m unittest -v tests_mult.test_pymult        # about 50 s; needs DATA_MULTI
```

- **Reuse from pysingle:** `pysingle/_numerics.py` (`qsortd`, `qsortdsi`, `F_CDF`, `normal_cdf`), `pysingle/script.py` (`parse_with_table`, the script-line loop shared by both parsers), `pysingle/market.py` (`read_market`) and `pysingle/summary.py`. A change to any of these affects both ports, so run both test suites.
- **How files map:** `_linalg.py` is EVEC_RS.CPP plus INVERT.CPP. `_janus.py` is JANUS.CPP; one kernel runs every `compute_*` step and the getters extract the outputs. `indicators.py` holds COMP_VAR.CPP and TREND_CMMA.CPP. `script.py` has MULT's keyword table and lookback checks. `markets.py` reads the market list and does the date merge from MULT.CPP.
- **Speed-ups that keep the bits:**
  - one-bar log returns and ATR log terms are computed once, but every sum keeps its C++ order;
  - `comp_var(..., cache=dict)` shares work between variables: per-market TREND/CMMA for each (lookback, ATR length), eigenvalues for each lookback, and the JANUS arrays for each lookback;
  - `parse_masters_text` has a regex fast path for well-formed lines and falls back to the character-level C reader for every other line.
- **Deliberate differences from the C++:** the whole script is checked before anything is computed, so a too-short lookback (`LookbackError`, same message) aborts at once. There's no key-press wait, and errors exit with status 1. Arrays that the C++ leaves uninitialized (`CMA_OOS` on bars that aren't up-trend bars) are zero, which matches the reference.
- **References:** `reference_mult/build.bat` builds `MULT.exe`. The run folders `reference_mult/run_*` contain a directory junction `DATA_MULTI` that points at the real folder. The data comes from `tests_mult/data/ref_*`. `MULT_DEMO_100.TXT` is `C_PROGRAMS/MISC/MULT_DEMO.TXT` with `DELTA COHERENCE 60` changed to `100`; the original aborts in the C++ because 60 < 100 markets.

## Building

The code targets **Windows / MSVC only**: it uses `<windows.h>`, `<conio.h>` (`_getch`), `GetLocalTime`, `_fullpath`, `_strupr`, `fopen_s`/`strcpy_s`, and `__int64`. Compile all `.CPP` files in one folder together, e.g. from a Visual Studio Developer prompt:

```
cd C_PROGRAMS\Single
cl /EHsc /O2 /Fe:SINGLE.exe *.CPP
```

Folders must not be mixed. Files with the same name differ between folders (`COMP_VAR.CPP`, `CONST.H`, `CLASSES.H`, `FUNCDEFS.H`, `TESTS.CPP`, `LEGENDRE.CPP`, `TREND_CMMA.CPP`, and the `MEM64.CPP` copy in `ROC/`). `STATS.CPP`, `QSORTD.CPP` and `MEM64.CPP` are identical in Single, Paired and Mult. If you fix a bug in one of the shared files, apply the same fix to the other copies.

`ROC.CPP` has a `#if 1 / #else` block around argument parsing. The `#else` branch hard-codes diagnostic paths. Its usage message says "SINGLE" by mistake.

## Architecture (Single / Paired / Mult)

All three programs follow the same pipeline in `main()`:

1. **Read market file(s)** into parallel `date/open/high/low/close/volume` arrays, which grow in `MKTBUF` chunks. Each line has the format `YYYYMMDD Open High Low Close [Volume]`. The 8-digit date must start in column 0 and fields are separated by space, tab or comma. Bars where the high/low don't bracket the open/close are rejected. `MULT` reads a list file of market filenames (the market name is the filename without path and extension). It then **date-aligns** all markets and keeps only the dates that every market has.
2. **Parse the script file** one line at a time: `UserName: KEYWORD WORDS p1 p2 p3 p4`. Each line is uppercased, and `;` starts a comment. Names are at most `MAX_NAME_LENGTH` (15) characters and must be unique. A long `if/else strncmp` chain in the main file maps keywords to `VAR_*` codes in `CONST.H` and clamps parameters with `get_N_params(lower, upper, ...)`. See `C_PROGRAMS/MISC/*_DEMO.TXT` for every keyword with sample parameters.
3. **Compute** each variable with `comp_var(...)` in `COMP_VAR.CPP`, one big dispatch on `var_num`. It returns `n_done`, `first_date` and `last_date` (the valid range). The program prints summary stats for each variable (from `TESTS.CPP`: mean, min, max, IQR, range/IQR, relative entropy).
4. **Write `OUTVARS.TXT`** to the current directory: a header line `Date name1 name2 ...`, then one row per date starting after the largest warm-up period of any variable (`front_bad`).
5. Wait for a keypress (`_getch`) before exiting, so the programs aren't suited to non-interactive runs.

**To add an indicator:** add a `VAR_*` constant in that folder's `CONST.H`, a keyword branch in the main `.CPP` script parser, and a computation branch in that folder's `COMP_VAR.CPP`. Complex indicators are classes in `CLASSES.H`, implemented in their own files (e.g. `FTI.CPP`, `INFORM.CPP` Entropy/MutInf, `JANUS.CPP`, `PURIFY.CPP`). Declare shared free functions in `FUNCDEFS.H`.

**Memory:** all allocation goes through the `MALLOC/FREE/REALLOC` macros in `CONST.H`. With `MEMDEBUG 1` (the default) they map to the `memalloc`-family functions in `MEM64.CPP`, which track usage and write `MEM.LOG`. Use these macros, not raw `malloc`. Errors are handled with `goto FINISH`, which frees everything.

## ROC program (C++)

`ROC` reads a market file plus a signal file (`YYYYMMDD value` per line). The target for each signal date is the next-bar log return `log(close[j+1]/close[j])`. It prints and logs (`ROC.LOG`) a table over the fractile bins hard-coded at the top of `ROC.CPP` (there's a `#if` to switch to a finer set), finds the optimal long and short thresholds by profit factor, and computes MCPT p-values (`opt_MCPT`).

## Python port of PAIRED (`pypaired/`)

An exact port of `Paired/`, built like the other two. Its `OUTVARS.TXT` must stay **byte-identical** to the C++. Market 1 is the market the indicators describe (a stock); market 2 is the reference (e.g. OEX):

```
python -m pypaired DATA_PAIRED\AAPL.txt DATA_PAIRED\OEX.txt DATA_PAIRED\PAIRED_DEMO.TXT [-o OUTVARS.TXT]
python -m unittest -v tests_paired.test_pypaired    # about 10 s; inputs are copies in tests_paired/data
```

- **How files map:** `_svd.py` is SVDCMP.CPP. `indicators.py` holds COMP_VAR.CPP, SPEARMAN.CPP and PURIFY.CPP. `script.py` has PAIRED's keyword table and the "all PURIFY lookbacks zero" check. `api.py` has the two-market date merge from PAIRED.CPP.
- **Reuse:** `trend`/`cmma` come from `pymult.indicators` (TREND_CMMA.CPP is the same in Mult and Paired). `qsortds`, `legendre_3` (its first two vectors equal `legendre_2`) and `normal_cdf` come from `pysingle/_numerics.py`. Spearman's rank sums depend on the exact `qsortds` tie order.
- **C++ quirks kept:** Purify computes its Legendre coefficients for `lookback` points but uses only the first `trend_length`/`accel_length` of them. If the SVD has more columns than rows (lookback 3 with 3 predictors), the variable has no valid values.
- **References:** `reference_paired/build.bat` builds `PAIRED.exe`. The run folders are `reference_paired/run_*`, and the outputs are in `tests_paired/data/ref_*`. `MarketListNames.txt` and `STOCKS.TXT` in DATA_PAIRED are not used by PAIRED, which takes the two market files on its command line.

## Python port of ROC (`pyroc/`)

An exact port of `ROC/`. Its `ROC.LOG` must stay **byte-identical** to the C++, MCPT p-values included:

```
python -m pyroc tests_roc\data\OEX.TXT tests_roc\data\SIG_CMMA.TXT [-o ROC.LOG]
python -m unittest -v tests_roc.test_pyroc          # about 7 s; inputs are in tests_roc/data
```

- **How files map:** `_rand.py` is RAND_KNUTH/`unifrand_fast` from RAND32.CPP; its state is an explicit array, seeded with 1 on every `analyze()` call because the C++ never seeds it. `core.py` holds `print_ROC`, `opt_thresh` and `opt_MCPT`. `signal.py` reads signal files and has ROC.CPP's signal/return matching loop. `api.py` has `analyze()` and builds the log text.
- **Reuse:** `qsortds` from `pysingle/_numerics.py`. QSORT.CPP's version is recursive, but the partitions are disjoint, so the explicit-stack port sorts identically. The market reader is `pysingle.market.read_market`, because ROC.CPP parses OHLC exactly as SINGLE does.
- **C++ quirks kept:** `main` passes `flip_sign=1`, so the reported thresholds are for the negated signal. `print_ROC` skips a bin when `k == nbins-1`, not `n-1`. The return is `log(close[j+1]/close[j])` with the C library `log` (`math.log`, not `np.log`).
- **Deliberate differences:** a bad signal line is reported with the signal file's name and line (the C++ names the market file and `nprices+1`). Zero signal/return pairs or fewer than two bars raise an error, where the C++ has undefined behaviour. The market may also be a CSV, and the signal a date-indexed Series (for example a column of `res.outvars`).
- **References:** `reference_roc/build.bat` builds `ROC.exe`. The run folders are `reference_roc/run_*`, and the outputs are in `tests_roc/data/ref_*`. `OEX.TXT` is `reference/OEX.TXT`; the `SIG_*.TXT` files were made from `tests/data/ref_demo_OUTVARS.TXT`, plus hand-made edge cases.

## Python port of MISC (`pymisc/`)

Exact ports of `C_PROGRAMS/MISC/PART.CPP` (`partition`) and `BREAK_MEAN.CPP` (`compute_break_mean`, `compute_break_mean_corr`, and the VarScreen driver `break_mean`, whose `report` is the text its `audit()` writes):

```
python -m pymisc OUTVARS.TXT --min 20 --max 100 --comparisons 10 --reps 100   # or --lag 5 for the serial-correlation version
python -m unittest -v tests_misc.test_pymisc        # about 20 s; inputs are in tests_misc/data
```

- **Reuse:** `u_test` (STATS.CPP's `U_test`) was added to `pysingle/_numerics.py` and `fast_unif` (RAND32.CPP) to `pyroc/_rand.py`; the MCPT row shuffle uses `pyroc`'s `unifrand_fast`, seed 1 (VarScreen never seeds it).
- **Threads:** `break_mean` runs the predictors in a thread pool (the kernels are `nogil`), like the C++ threads. Each predictor is independent, so the thread count never changes the result.
- **Deliberate differences:** inputs where the C++ reads outside its arrays or leaves results uninitialized raise `ValueError`; an `ibreak` the C++ would leave uninitialized is -1.
- **References:** the MISC files have no `main`, so `reference_misc/harness.cpp` supplies VarScreen's environment (`audit` to stdout, the database globals) and `#include`s them unchanged; `reference_misc/build.bat` links it with Masters' own `Single/STATS.CPP`, `QSORTD.CPP`, `MEM64.CPP` and `ROC/RAND32.CPP`. The outputs are in `tests_misc/data/ref_*` (PART bounds and bins, raw criteria to 17 digits, whole reports).
