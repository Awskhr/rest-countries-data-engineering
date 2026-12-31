import pandas as pd
RAW_FILE="final_extraction.csv"
CLEAN_FILE="countrydf_cleaned.csv"

def read_table(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])

def fill(df,country,column,value):
    empty = (df["names_common"]==country)&df[column].isna()
    df.loc[empty,column]=value

def check(df):
    problems=[]
    if len(df)<200:
        problems.append(f"only {len(df)} rows")
    if df["names_common"].duplicated().any():
        problems.append("duplicate country names")
    if (df["population"]<0).any():
        problems.append("negative population")
    if (df["area_kilometers"]<=0).any():
        problems.append("area is zero or negative")
    #entities without an ISO code are allowed to stay empty
    missing=df.drop(columns="codes_alpha_2").isna().sum()
    if missing.any():
        problems.append(f"missing values: {missing[missing > 0].to_dict()}")
    if problems:
        raise ValueError("Cleaned data failed the checks: "+"; ".join(problems))

def clean():
    df=read_table(RAW_FILE).drop(columns="Unnamed: 0",errors="ignore")
    #an empty border list means the country has no land neighbours
    df["borders"]=df["borders"].fillna("No land borders")
    #territories use the currency of the country that governs them
    fill(df,"Bouvet Island","currencies","Norwegian krone")
    fill(df,"Heard Island and McDonald Islands","currencies","Australian dollar")
    fill(df,"Antarctica","currencies","No official currency")
    fill(df,"Antarctica","languages","No official language")
    #Namibia's real code is "NA" which can be lost when reading a CSV
    fill(df,"Namibia","codes_alpha_2","NA")
    check(df)
    df.to_csv(CLEAN_FILE,index=False)
    print(f"Clean:    {len(df)} rows saved to {CLEAN_FILE}")

if __name__== "__main__":
    clean()
