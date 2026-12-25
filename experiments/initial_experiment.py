import pandas as pd

from src.data.generate import generate_moons

def main():
    #generate the dataset from the generate fn
    X, y = generate_moons()

    #make the dataframe by combining the features and reference labels
    df = pd.DataFrame(X, columns=["x1", "x2"])
    df["label"] = y

    #save the original dataset
    output_path = "data/raw/moons.csv"
    df.to_csv(output_path, index=False)

    print("dataset saved successfully")
    print(f"saved to: {output_path}")
    print("dataset shape:", df.shape)
    print(df.head())

if __name__ == "__main__":
    main()
      