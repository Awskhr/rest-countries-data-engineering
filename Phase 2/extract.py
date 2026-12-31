import os
import pandas as pd
import requests
from dotenv import load_dotenv

URL = "https://api.restcountries.com/countries/v5"
PAGE_SIZE = 100
RAW_FILE = "final_extraction.csv"

COLUMNS = ["names_common","codes_alpha_2","region","population","area_kilometers","landlocked","cars_driving_side","date_start_of_week","classification_un_member","classification_sovereign","units_measurement_system","borders","calling_codes",
           "continents","currencies","languages",]

def download_countries(api_key):
    headers = {"Authorization": f"Bearer {api_key}"}
    rows = []
    while True:
        params={"limit":PAGE_SIZE, "offset":len(rows)}
        response=requests.get(URL,headers=headers,params=params,timeout=30)
        response.raise_for_status()#stop with a clear error if the request failed
        page=response.json()["data"]["objects"]
        rows+=page
        if len(page) < PAGE_SIZE:
            return rows

def flatten(rows):
    df=pd.json_normalize(rows,sep="_")[COLUMNS].copy()
    for col in ["borders","calling_codes","continents"]:
        df[col]=df[col].apply(", ".join)
    for col in ["currencies", "languages"]:
        df[col]=df[col].apply(lambda items:", ".join(i["name"] for i in items))
    return df.replace("", pd.NA)

def extract():
    load_dotenv()  # reads the .env file
    api_key = os.getenv("REST_COUNTRIES_API_KEY")
    if not api_key:
        raise SystemExit("REST_COUNTRIES_API_KEY is missing. See .env.example.")
    df=flatten(download_countries(api_key))
    df.to_csv(RAW_FILE,index=False)
    print(f"Extract:  {len(df)} rows saved to {RAW_FILE}")

if __name__ == "__main__":
    extract()
