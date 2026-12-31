import json
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from clean import read_table
from features import FEATURES_FILE

PREDICTIONS_FILE = "model_predictions.csv"
METRICS_FILE = "model_metrics.json"
#population_density is left out on purpose: it is calculated from population,
#so using it would give the model the answer.
INPUTS=["num_languages","num_currencies","log_area","no_land_borders","un_member","in_americas","in_antarctic","in_asia","in_europe","in_oceania"]

def train():
    df=read_table(FEATURES_FILE)
    df=df[df["population"]>0].copy()#log of 0 does not exist

    #the model needs numbers, so yes/no facts become 1 or 0.
    #a country with 0 in every region column is in Africa.
    df["un_member"]=df["classification_un_member"].astype(int)
    df["in_americas"]=(df["region"]=="Americas").astype(int)
    df["in_antarctic"]=(df["region"]=="Antarctic").astype(int)
    df["in_asia"]=(df["region"]=="Asia").astype(int)
    df["in_europe"]=(df["region"]=="Europe").astype(int)
    df["in_oceania"]=(df["region"]=="Oceania").astype(int)

    #Step 1:separate the features from the target
    feature=df[INPUTS].copy()
    target=np.log10(df["population"])

    #Step 2:split into 80% training and 20% testing data
    X_train,X_test,y_train,y_test = train_test_split(feature,target,test_size=0.2,random_state=0)
    #Step 3:train the model on the training data only
    model=LinearRegression()
    model.fit(X_train, y_train)

    #Step 4:evaluate it. score() returns R2 (1 is perfect)
    metrics={"train_countries":len(X_train),"test_countries":len(X_test),"train_r2":round(model.score(X_train,y_train),3),"test_r2":round(model.score(X_test,y_test),3)}

    #Step 5:predict, and undo the log to get the number of people
    df["predicted_population"]=(10**model.predict(feature)).round().astype("int64")
    df["data_set"]="train"
    df.loc[X_test.index,"data_set"]="test"
    columns=["names_common","codes_alpha_2","region","data_set","population","predicted_population"]
    df[columns].to_csv(PREDICTIONS_FILE, index=False)
    with open(METRICS_FILE, "w") as file:
        json.dump(metrics, file, indent=2)

    print(f"Model:    R2 {metrics['train_r2']} on training data, "f"{metrics['test_r2']} on testing data")

if __name__ == "__main__":
    train()
