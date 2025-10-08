import os, io, zipfile, requests, pandas as pd

DATA_DIR = "data"
CSV_NAME = "training.1600000.processed.noemoticon.csv"
OUTPUT_SAMPLE = os.path.join(DATA_DIR, "raw_tweets.csv")
URL = "http://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip"

def load_and_prepare_data(url: str, data_dir: str = DATA_DIR) -> pd.DataFrame:
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, CSV_NAME)

    if not os.path.exists(csv_path):
        print("Téléchargement du jeu de données…")
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            z.extractall(data_dir)
        print("Téléchargement et extraction terminés.")

    cols = ['sentiment','id','date','query','user','text']
    df = pd.read_csv(csv_path, header=None, names=cols, encoding='latin-1')
    df = df[['sentiment','text']].dropna()
    df['sentiment'] = df['sentiment'].replace({4: 1})  # 0=neg, 1=pos
    return df

if __name__ == "__main__":
    df = load_and_prepare_data(URL).sample(n=50000, random_state=42)
    df.to_csv(OUTPUT_SAMPLE, index=False)
    print(f"Échantillon sauvegardé → {OUTPUT_SAMPLE} ({len(df)} lignes)")
