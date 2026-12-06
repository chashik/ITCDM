"""Lab 10: the list of the series of the data set D9 for the electronic supplement (results/lab10/d9_series.csv).

For every series of data/processed/d9/sources.csv and for the exchange rates of the panels: the country, the indicator,
the source, the identifier of the series at its producer (data set and series code, table or file), the unit, the number
of months, the first and last month, the raw files it is read from (data/raw/d9) and the dates on which they were
downloaded (column local_copy of data_manifest.csv).

Run (from code/):  python -m lab10_economies.series_list   (run.py calls it before the report)
"""
from __future__ import annotations

import fnmatch

import pandas as pd

from dmfin.manifest import MANIFEST

from .paths import DATA, RESULTS

GOODS_HICP = {"price_flour_wheat": "CP01112", "price_milk": "CP01141", "price_sugar": "CP01181",
              "price_petrol": "CP07222", "price_petrol_index": "CP07222"}
GUS_VARS = {"price_flour_wheat": "4953, 1749185", "price_milk": "4975", "price_sugar": "4994", "price_petrol": "196398"}
IMF_MFS = {"policy_rate": "MFS166", "lending_rate_all": "MFS162", "deposit_rate_all": "MFS135", "gov_bond_10y": "S13BOND"}
CC3 = {"BY": "BLR", "PL": "POL", "RU": "RUS", "LT": "LTU"}


def identify(country: str, ind: str, source: str) -> tuple[str, str]:
    """(identifier of the series at its producer, glob of its raw files under data/raw/d9)."""
    base = ind.removesuffix("_annual").removesuffix("_avg")
    if source == "Belstat":
        if ind.startswith("price_"):
            return "Belstat, average retail prices of goods, monthly tables", "belstat/goods/*"
        return "Belstat, consumer price index, 2010 = 100 (IPC-0926.xlsx)", "belstat/IPC-0926.xlsx"
    if source == "FAO FPMA":
        if country == "BY":
            return "FAO GIEWS FPMA, series 9b5697fb-4ad4-4a15-a6e8-23ad23157ab3", "fao/series_9b5697fb*"
        g = "flour" if "flour" in ind else "milk"
        code = {"flour": "51e217ea-0635-4028-8e27-5c11c36508c2", "milk": "2daade04-cf07-4d68-8333-7ea6804774bb"}[g]
        return f"FAO GIEWS FPMA, series {code}", f"fao/series_RUS_{g}.json"
    if source == "IMF CPI":
        return f"IMF STA CPI, {CC3[country]}.CPI._T.YOY_PCH_PA_PT.M", "imf/cpi.json"
    if source == "IMF MFS":
        return f"IMF STA MFS_IR, {CC3[country]}, {IMF_MFS[base]}", "imf/mfs_ir.xml"
    if source == "NBRB API":
        return "NBRB API, refinancingrate", "nbrb_api/refinancingrate.json"
    if source == "NBRB xlsx":
        return ("NBRB, average interest rates on new loans and deposits, avgintratesdyn/YYYY_ru.xlsx, sheet НВ",
                "manual/nbrb/www.nbrb.by/statistics/financialmarkets/avgintratesdyn/*")
    if source == "NBRB bulletin":
        table = "3.38/3.39" if ind.startswith("gov_bond") else "3.7"
        return f"NBRB statistical bulletin, table {table}", "manual/nbrb/www.nbrb.by/publications/bulletin/*"
    if source == "Minfin register":
        return "Ministry of Finance of Belarus, register of bonds in circulation (obl_obr_MMYY.xlsx)", "minfin_by/register/*"
    if source == "Eurostat HICP":
        if ind.startswith("price_"):
            return (f"Eurostat prc_hicp_midx, geo={country}, coicop={GOODS_HICP[ind]}, unit=I15",
                    f"eurostat/midx_{GOODS_HICP[ind]}_{country}.json")
        ds = "prc_hicp_manr" if ind == "cpi_yoy" else "prc_hicp_mmor"
        return f"Eurostat {ds}, geo={country}, coicop=CP00", f"eurostat/{ds}_{country}.json"
    if source == "OECD CPI":
        return (f"OECD DSD_PRICES@DF_PRICES_ALL, {CC3[country]}.M.N.CPI.PA._T.N.GY",
                f"oecd/cpi_{CC3[country].lower()}.csv")
    if source == "NBP":
        return "NBP, reference rate (stopy_procentowe_archiwum.xml)", "nbp/stopy_archiwum.xml"
    if source == "BIS":
        return "BIS WS_CBPOL, M.PL", "bis/cbpol.csv"
    if source == "NBP MIR":
        return "NBP MIR, stopy_proc_pl_srdW.xlsx, sheet 4 OPN2PLN, housing loans", "nbp/mir/*"
    if source == "ECB MIR":
        cur = "PLN" if country == "PL" else "EUR"
        return f"ECB MIR, M.{country}.B.A2C.A.R.A.2250.{cur}.N", f"ecb/mir_{country.lower()}.csv"
    if source == "Eurostat":
        geo = "EA" if ind.endswith("_ea") else country
        return f"Eurostat irt_lt_mcby_m, geo={geo}", f"eurostat/irt_lt_mcby_m_{geo}.json"
    if source == "GUS annual x HICP":
        hicp = GOODS_HICP[ind]
        return (f"GUS BDL variable {GUS_VARS[ind]}; Eurostat prc_hicp_midx, geo=PL, coicop={hicp}",
                "gus/annual_*")
    if source == "GUS annual":
        return f"GUS BDL variable {GUS_VARS[ind.removesuffix('_annual')]}", "gus/annual_*"
    if source == "EC Oil Bulletin":
        return "European Commission, Weekly Oil Bulletin, prices with taxes, Euro-super 95", "ec_oil/history.xlsx"
    if source in ("obligacjeskarbowe.pl", "computed"):
        t = ind.split("_")[1]
        what = "issue pages" if source != "computed" else "computed from the issue pages"
        return f"obligacjeskarbowe.pl, savings bonds {t}, {what}", f"obligacje/issues/{t}*"
    if source.startswith("EEC"):
        if ind.startswith("cpi_item"):
            return "EEC, info blocks on consumer prices, InfoCPIyyyy12.pdf", "eec/InfoCPI*"
        if ind.startswith("price_"):
            return "EEC, info blocks on consumer prices, InfoCPIyyyy12.pdf", "eec/InfoCPI*"
        f = "CPI_1.xls" if ind == "cpi_mom" else "CPI_3.xls"
        return f"EEC, Series_CPI/{f}", f"eec/{f}"
    if source.startswith("Bank of Russia"):
        if ind == "cpi_yoy" or source.endswith("(monthly table)"):
            return "Bank of Russia, table Inflation and key rate (hd_base/infl)", "cbr/infl.html"
        if base == "policy_rate":
            return "Bank of Russia, key rate (hd_base/KeyRate)", "cbr/keyrate.html"
        if ind == "mortgage_rate":
            return "Bank of Russia, 02_13_Rates_mortgage.xlsx", "cbr/02_13_Rates_mortgage.xlsx"
        if ind == "housing_loan_rate":
            return "Bank of Russia, 02_08_Rates_housing.xlsx", "cbr/02_08_Rates_housing.xlsx"
        return "Bank of Russia, zero-coupon yield curve of federal loan bonds (hd_base/zcyc_params)", "cbr/zcyc.html"
    if source == "Moscow Exchange":
        return "Moscow Exchange, index RGBITR", "moex/rgbitr_*"
    if source == "ECB":
        code = "MRR_FR" if ind.endswith("_mro") else "DFR"
        return f"ECB FM, D.U2.EUR.4F.KR.{code}.LEV", "ecb/mro.csv" if code == "MRR_FR" else "ecb/dfr.csv"
    return "", ""


FX = [("BY", "IMF ER", "IMF STA ER, BLR, national currency per US dollar, period average", "imf/er_BLR.xml", "BYN/USD"),
      ("PL", "IMF ER", "IMF STA ER, POL, national currency per US dollar, period average", "imf/er_POL.xml", "PLN/USD"),
      ("RU", "IMF ER", "IMF STA ER, RUS, national currency per US dollar, period average", "imf/er_RUS.xml", "RUB/USD"),
      ("LT", "ECB", "ECB EXR, M.USD.EUR.SP00.A", "ecb/exr_usd.csv", "USD/EUR")]


def main():
    src = pd.read_csv(DATA / "sources.csv")
    long = pd.read_csv(DATA / "monthly_long.csv")
    span = long.groupby(["country", "indicator", "source"])["month"].agg(["min", "max"])
    man = pd.read_csv(MANIFEST)
    man = man[man["file"].str.startswith("d9/")].assign(rel=lambda d: d["file"].str[3:])

    def dates(glob: str) -> str:
        hit = man[man["rel"].map(lambda f: fnmatch.fnmatch(f, glob))]["local_copy"].dropna()
        if hit.empty:
            return ""
        a, b = hit.min(), hit.max()
        return a if a == b else f"{a} ... {b}"

    rows = []
    for _, r in src.iterrows():
        ident, glob = identify(r["country"], r["indicator"], r["source"])
        k = (r["country"], r["indicator"], r["source"])
        first, last = span.loc[k] if k in span.index else ("", "")
        rows.append({"country": r["country"], "indicator": r["indicator"], "source": r["source"], "identifier": ident,
                     "unit": r["unit"], "months": r["months"], "first month": first, "last month": last,
                     "raw files (data/raw/d9)": glob, "downloaded": dates(glob)})
    for c, s, ident, glob, unit in FX:
        rows.append({"country": c, "indicator": "fx_usd", "source": s, "identifier": ident, "unit": unit, "months": 61,
                     "first month": "2020-12", "last month": "2025-12", "raw files (data/raw/d9)": glob,
                     "downloaded": dates(glob)})
    out = pd.DataFrame(rows)
    missing = out[out["identifier"] == ""]
    out.to_csv(RESULTS / "d9_series.csv", index=False)
    print(f"{len(out)} series written to results/lab10/d9_series.csv; without identifier: {len(missing)}")
    print(out.groupby("country").size().to_string())


if __name__ == "__main__":
    main()
