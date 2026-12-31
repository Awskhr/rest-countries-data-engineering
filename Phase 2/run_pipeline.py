import sys
from clean import clean
from extract import extract
from features import build_features
from model import train

if __name__ == "__main__":
    if "--download" in sys.argv:
        extract()
    clean()
    build_features()
    train()
    print("Pipeline finished.")
