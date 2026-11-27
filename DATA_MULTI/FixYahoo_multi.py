# -*- coding: utf-8 -*-
"""
Download daily prices of the OEX stocks from Yahoo Finance and write them in
Masters' format (YYYYMMDD Open High Low Close Volume), plus a market list
(MarketListNames.txt), a MULT script (MULT_DEMO2.TXT) and STOCKS.TXT.

Everything is written to OUT_DIR, by default the DOWNLOAD folder next to this
script, so the existing data in DATA_MULTI (which the pymult tests use) and
its hand-corrected MarketListNames.txt are never overwritten.  Copy the files
over yourself if you want to replace them.

Fixes compared with the previous version:
  * Columns are selected by name and written in the order Masters' programs
    read them: Date Open High Low Close Volume.  The old code wrote Yahoo's
    alphabetical order (Close High Low Open), which silently swaps open and
    close with current yfinance versions.
  * AUTO_ADJUST = False keeps unadjusted (split-adjusted only) prices, as in
    the existing DATA_MULTI files; new yfinance versions adjust by default.
  * The empty-data check comes before the data is used, so a ticker Yahoo no
    longer has (e.g. FRC, SIVB, ATVI) is reported and skipped cleanly.
  * Rate-limit errors from Yahoo are retried a few times.
  * The market list uses absolute paths to OUT_DIR (it used
    C:\\JANUS_TRADING_SEMINAR\\, which does not exist), so MULT and pymult can
    read it from any folder.
  * Names MULT cannot read (it accepts only letters, digits and _ in a market
    name, so not BRK-B) are downloaded but left out of the list, as in the
    existing MarketListNames.txt.  The list then holds the first N_LIST
    readable markets: AAPL to DUK for the full list below.
  * The list, MULT_DEMO2.TXT and STOCKS.TXT use only markets actually
    downloaded, instead of failing with "list index out of range".
  * fillna(method=...) (deprecated in pandas) is replaced by ffill()/bfill(),
    and the output files are written directly instead of redirecting sys.stdout.
"""
import datetime
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

OUT_DIR = Path(__file__).resolve().parent / "DOWNLOAD"
AUTO_ADJUST = False
N_LIST = 100        # how many markets go into MarketListNames.txt / MULT_DEMO2.TXT
RETRIES = 3

start_date = datetime.datetime(2013, 1, 9)
end_date = datetime.datetime(2023, 4, 9)
#end_date=datetime.datetime(2020, 1, 9)
#end_date= datetime.datetime.now()

#506 OEX stock list (from IVV_iSharesOEX.xlsx)
stock_list = ["AAPL","MSFT","AMZN","NVDA","BRK-B","GOOGL","TSLA","GOOG","XOM","UNH","JPM","JNJ","META","V","PG","HD","MA","CVX","MRK","ABBV","LLY","PEP","BAC","PFE","AVGO","KO","COST","TMO","WMT","CSCO","MCD","DIS","WFC","ABT","LIN","ACN","DHR","VZ","CRM","CMCSA","TXN","PM","BMY","ADBE","NKE","RTX","NEE","NFLX","QCOM","T","ORCL","UPS","COP","HON","MS","AMD","LOW","AMGN","GS","SCHW","CAT","UNP","INTU","IBM","SBUX","DE","SPGI","ELV","CVS","LMT","PLD","BA","MDT","AXP","INTC","BLK","GILD","C","AMAT","BKNG","ADI","ADP","GE","AMT","CI","TJX","MDLZ","SYK","CB","TMUS","NOW","MO","PYPL","PGR","ISRG","REGN","MMC","ZTS","TGT","SLB","DUK","VRTX","FISV","SO","ETN","NOC","BDX","BSX","CME","EOG","LRCX","ITW","CSX","USB","HUM","PNC","EQIX","MU","AON","TFC","APD","CL","MMM","MPC","ICE","FCX","CCI","WM","EL","GM","SNPS","ATVI","KLAC","CDNS","HCA","GD","SHW","ORLY","NSC","VLO","MCK","SRE","FDX","EMR","XTSLA","DG","AZO","PSX","GIS","D","MET","EW","F","PXD","AEP","PSA","USD","MRNA","NXPI","MAR","MCO","APH","ROP","ADM","AIG","PH","CTVA","MCHP","MSI","TRV","JCI","OXY","KMB","DXCM","COF","TT","A","NUE","ADSK","MSCI","EXC","CMG","O","DOW","CHTR","LHX","TEL","SPG","CNC","ECL","HLT","AJG","IQV","BIIB","AFL","IDXX","ROST","HES","MNST","FIS","SYY","TDG","FTNT","WMB","PCAR","CTAS","BK","CARR","PRU","STZ","DD","AMP","XEL","DVN","YUM","PAYX","WELL","HSY","ALL","OTIS","NEM","KMI","CMI","WBD","HAL","ANET","ROK","ON","CTSH","ED","AME","VICI","STT","MTD","KHC","URI","APTV","RMD","ILMN","ODFL","DFS","PEG","PPG","BKR","KDP","GPN","DLTR","DLR","OKE","GWW","CPRT","FAST","ALB","EA","CSGP","WEC","DHI","KR","KEYS","SBAC","CDW","GEHC","ENPH","MTB","ES","VRSK","CBRE","ULTA","RSG","IT","EIX","GLW","CEG","HPQ","ZBH","AWK","WBA","ABC","ACGL","TSCO","PCG","WTW","ANSS","GPC","FANG","FITB","HIG","TROW","LYB","EFX","AVB","EBAY","LEN","VMC","DAL","IFF","FTV","IR","WST","PWR","WY","ARE","MLM","ALGN","HBAN","FRC","DTE","ETR","AEE","EQR","RF","FE","MPWR","EXR","LH","RJF","DOV","CFG","PFG","PPL","CHD","CAH","BAX","CTRA","TDY","HPE","HOLX","LUV","VTR","STLD","NTRS","NDAQ","CINF","CLX","MAA","WAB","MKC","OMC","WAT","STE","XYL","LVS","INVH","VRSN","SWKS","CNP","BALL","TSN","DRI","EPAM","MOS","CMS","CAG","K","TTWO","TRGP","KEY","EXPD","IEX","AES","BBY","CF","MOH","AMCR","SIVB","BR","SEDG","UAL","COO","MRO","FMC","ATO","SYF","FSLR","FDS","DGX","SJM","PKI","EXPE","TER","ETSY","HWM","J","NVR","RCL","TXT","FLT","IRM","JBHT","RE","GRMN","ZBRA","ESS","AVY","LKQ","LW","PAYC","INCY","NTAP","IPG","VTRS","POOL","EVRG","CBOE","TYL","MGM","LDOS","WRB","PTC","UDR","BRO","LNT","PEAK","SNA","HRL","MKTX","IP","TRMB","KIM","PKG","EQT","STX","APA","SWK","WDC","CPT","CTLT","PHM","HST","JKHY","L","BFB","NDSN","MAS","CHRW","CE","GEN","BWA","MTCH","AKAM","TECH","NI","PARA","CDAY","CRL","GL","TFX","HSIC","WYNN","FOXA","CZR","KMX","CPB","CCL","DPZ","BIO","TPR","QRVO","TAP","AAL","EMN","JNPR","ALLE","LYV","REG","BBWI","BXP","UHS","CMA","PNR","HII","RHI","FFIV","AAP","BEN","PNW","AOS","ROL","WRK","VFC","IVZ","FRT","NRG","WHR","ZION","GNRC","XRAY","HAS","SBNY","SEE","NCLH","AIZ","NWSA","OGN","DXC","ALK","MHK","NWL","UBFUT","LNC","RL","FOX","DVA","LUMN","DISH","NWS"]


def file_name(symbol):
    """Market (file) name for a Yahoo symbol: ^OEX -> OEX."""
    return symbol.replace("^", "")


def mult_readable(name):
    """True if MULT accepts the name (see the market-list rules in MULT.CPP)."""
    return re.fullmatch(r"[A-Za-z0-9_]{1,14}", name) is not None


def download(stock):
    for attempt in range(RETRIES):
        try:
            return yf.download(stock, start=start_date, end=end_date,
                               auto_adjust=AUTO_ADJUST, multi_level_index=False,
                               progress=False)
        except Exception as e:  # yfinance raises YFRateLimitError on HTTP 429
            if "Rate" in type(e).__name__ and attempt < RETRIES - 1:
                print(f"  rate limited, waiting {30 * (attempt + 1)} s...")
                time.sleep(30 * (attempt + 1))
            else:
                raise
    return pd.DataFrame()


OUT_DIR.mkdir(exist_ok=True)
filtered_list = []

for stock in stock_list:
    name = file_name(stock)
    try:
        print(f"Fetching {stock}...")
        time.sleep(1)  # Delay to avoid 429 errors

        stock_data = download(stock)
        if stock_data.empty:
            print(f"Warning: No data for {stock}")
            continue

        sd = stock_data[["Open", "High", "Low", "Close", "Volume"]]
        sd.index.name = "Date"
        sd.to_csv(OUT_DIR / f"{name}.csv")
        print(f"Saved {name}.csv")

        df = pd.read_csv(OUT_DIR / f"{name}.csv")
        df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y%m%d")
        df.replace([np.inf, -np.inf, "nan"], np.nan, inplace=True)
        df = df.ffill().bfill()
        if df.isnull().sum().sum() > 0:
            print(f"{stock}: still has missing values")
        if df.isin([np.inf, -np.inf]).any().any():
            print(f"{stock}: has infinite values")

        # Make High/Low bracket Open and Close (Masters' programs reject bars that don't)
        ohlc = df[["Open", "High", "Low", "Close"]]
        df["High"] = ohlc.max(axis=1)
        df["Low"] = ohlc.min(axis=1)

        df[["Date", "Open", "High", "Low", "Close", "Volume"]].to_csv(
            OUT_DIR / f"{name}.txt", header=None, index=None, sep=" ", mode="w")
        print(f"Saved {name}.txt")
        filtered_list.append(name)

    except Exception as e:
        print(f"Error fetching {stock}: {e}")

if not filtered_list:
    raise SystemExit("No market was downloaded, so no list or script was written.")

skipped = [n for n in filtered_list if not mult_readable(n)]
if skipped:
    print("Downloaded but not put in the market list (MULT cannot read these names): "
          + ", ".join(skipped))
markets = [n for n in filtered_list if mult_readable(n)][:N_LIST]
if len(markets) < N_LIST:
    print(f"Note: only {len(markets)} usable market(s); the list and script use those.")

#GET AS MANY STOCKS AS YOU NEED HERE (the first N_LIST usable downloaded markets)
with open(OUT_DIR / "MarketListNames.txt", "w") as f:
    for name in markets:
        f.write(str(OUT_DIR / f"{name}.txt") + "\n")

with open(OUT_DIR / "MULT_DEMO2.TXT", "w") as f:
    #COMPUTES THE INDEX MARKET (=BENCHMARK) a.k.a. Index
    f.write("J_INDEX_MKT: JANUS INDEX MARKET 100\n")
    #f.write("J_DOM_M0_100: JANUS DOM 100 0\n") #almost the same as J_INDEX_DOM_100:JANUS INDEX DOM 100

    #MOMENTUM INDICATOR 1:
    #The two RS_LEADEQ_100 & J_RS_LAGEQ_100 indicators are used to calculate a spread between leaders and laggards by taking the difference.
    #When the spread is above the 50-day-moving-average of the spread, the market still has momentum; otherwise it is in mean-reversion.
    f.write("J_RS_LEADEQ_100: JANUS RS LEADER EQUITY 100\n")
    f.write("J_RS_LAGEQ_100: JANUS RS LAGGARD EQUITY 100\n")

    #MOMENTUM INDICATOR 2:
    #The two RM_LEADEQ_100 & J_RM_LAGEQ_100 indicators are used to calculate a spread between leaders and laggards by taking the difference.
    #When the spread is above the 50-day-moving-average of the spread, the market still has momentum; otherwise it is in mean-reversion.
    #These 2 indicators are denoised versions of the indicators in 1
    #f.write("J_RM_LEADEQ_100: JANUS RS LEADER EQUITY 100\n")
    #f.write("J_RM_LAGEQ_100: JANUS RS LAGGARD EQUITY 100\n")

    #MOMENTUM INDICATOR 3:
    #When J_DOM_M0_100 is greater than the 50-day-moving-average of the J_DOM_M0_100, the market still has momentum; otherwise it is in mean-reversion.
    f.write("J_DOM_M0_100: JANUS DOM 100 0\n")

    #MOMENTUM INDICATOR 4:
    #Use another definition of spread: J_DOM_M0_100 minus J_DOE_M0_100.
    #When this spread is greater than the 50-day-moving-average of the spread, the market still has momentum; otherwise it is in mean-reversion.
    #f.write("J_DOM_M0_100: JANUS DOM 100 0\n")
    #f.write("J_DOE_M0_100: JANUS DOE 100 0\n")

    #TRADING SYSTEM INDICATORS:
    #the 3 equity curves of the 2 trading systems
    #f.write("J_CMA_OOS: JANUS CMA OOS 252\n") #DOM trigger entire universe p 346
    #f.write("J_LCMA_OOS: JANUS LEADER CMA OOS 252\n") #DOM trigger leader only p 350
    #f.write("J_OOS_AVG: JANUS OOS AVG 252\n") #this is the benchmark

    #INDIVIDUAL STOCK INDICATORS (FRACTILES based on RM):
    #The indicators J_FR_RM_1 ... refer to the leadership of the stocks listed in MarketListNames.txt
    #These indicators vary between 0 and 1. A value of < .5 indicates the stock is a LAGGARD, a value of > .5 indicates the stock is a LEADER.
    #for i in range(1, len(markets) + 1):
    #    f.write("J_FR_RM_" + str(i) + ": JANUS FRACTILE RM 100 " + str(i) + "\n")

    #INDIVIDUAL STOCK INDICATORS (FRACTILES based on RS):
    #The indicators J_FR_RS_1 ... refer to the leadership of the stocks listed in MarketListNames.txt
    #These indicators vary between 0 and 1. A value of < .5 indicates the stock is a LAGGARD, a value of > .5 indicates the stock is a LEADER.
    for i in range(1, len(markets) + 1):
        f.write("J_FR_RS_" + str(i) + ": JANUS FRACTILE RS 100 " + str(i) + "\n")

with open(OUT_DIR / "STOCKS.TXT", "w") as f:
    for name in markets:
        f.write(name + "\n")

print(f"Wrote MarketListNames.txt, MULT_DEMO2.TXT and STOCKS.TXT in {OUT_DIR}")


"""
#download the benchmark OEX ETF IVV for graphing and comparison:
#run with stock_list = ["IVV"]; the same loop downloads and converts it.
"""
