import os, re, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

RAW_PATH = os.path.join("data", "raw_tweets.csv")
STOP = set(ENGLISH_STOP_WORDS)

def preprocess_text(text: str) -> str:
    text = (str(text)).lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)  # URLs
    text = re.sub(r'@\w+|#', ' ', text)                 # mentions/hashtags
    text = re.sub(r'[^a-z\s]', ' ', text)               # non-letters
    tokens = [t for t in text.split() if t not in STOP and len(t) > 1]
    return " ".join(tokens)

if __name__ == "__main__":
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError("Lance d'abord: python src/load_data.py")

    df = pd.read_csv(RAW_PATH).dropna()
    print("Prétraitement en cours (sans NLTK)…")
    df["cleaned_text"] = df["text"].apply(preprocess_text)

    X, y = df["cleaned_text"], df["sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    os.makedirs("data", exist_ok=True)
    pd.DataFrame({"text": X_train, "sentiment": y_train}).to_csv("data/train.csv", index=False)
    pd.DataFrame({"text": X_test,  "sentiment": y_test }).to_csv("data/test.csv",  index=False)
    print("OK → data/train.csv & data/test.csv")
