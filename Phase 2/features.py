import numpy as np
from clean import CLEAN_FILE, read_table

FEATURES_FILE = "countrydf_features.csv"

def count_items(column, empty_label):
    counts = column.str.split(", ").str.len()
    return counts.where(column != empty_label, 0)


def build_features():
    df = read_table(CLEAN_FILE)
    #1.How many languages the country lists
    df["num_languages"]=count_items(df["languages"],"No official language")
    #2.How crowded the country is (people per square km)
    df["population_density"]=df["population"]/df["area_kilometers"]
    #3.How many currencies the country lists
    df["num_currencies"]=count_items(df["currencies"],"No official currency")
    #4.Area on a log scale, because a few countries are extremely large
    df["log_area"]=np.log10(df["area_kilometers"])
    #5.1 if the country has no land borders (mostly islands), otherwise 0
    df["no_land_borders"]=(df["borders"]=="No land borders").astype(int)

    df.to_csv(FEATURES_FILE,index=False)
    print(f"Features: 5 new columns saved to {FEATURES_FILE}")

if __name__ == "__main__":
    build_features()
