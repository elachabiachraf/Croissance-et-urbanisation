"""Download the WDI series used in the analysis into data/raw/.

Source: World Bank, World Development Indicators, through the open-numbers
mirror on GitHub (CC BY 4.0): github.com/open-numbers/ddf--open_numbers--world_development_indicators
"""

from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://raw.githubusercontent.com/open-numbers/ddf--open_numbers--world_development_indicators/master"
FILES = [
    "ddf--entities--geo--country.csv",
    *[
        f"datapoints/ddf--datapoints--{code}--by--geo--time.csv"
        for code in ["sp_urb_totl_in_zs", "ny_gdp_pcap_kd", "ny_gdp_pcap_kd_zg", "ny_gdp_pcap_pp_kd", "sp_pop_totl"]
    ],
]

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        target = RAW / Path(f).name
        urlretrieve(f"{BASE}/{f}", target)
        print("saved", target.relative_to(RAW.parents[1]))
