import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

TARGET_COLUMN = 'loan_status'
INPUT_PATH = "loan_data_raw/loan_data.csv"
OUTPUT_PATH = "preprocessing/loan_data_cleaned_automated.csv"

def preprocess_data(file_path):
    """
    Script otomatisasi preprocessing data.
    Meliputi: Cleaning, Outlier Removal, Scaling, dan Encoding.
    """
    
    # 1. Load Data
    print(f"[INFO] Memuat data dari: {file_path}")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"[ERROR] File tidak ditemukan.")
        return None

    print(f"Dataset awal: {df.shape}")

    # 2. Basic Cleaning
    initial_count = len(df)
    df = df.drop_duplicates()
    print(f"Duplikat dihapus: {initial_count - len(df)} baris.")

    # Hapus missing values
    df = df.dropna()
    print(f"Ukuran setelah dropna: {df.shape}")

    # 3. Handling Outlier (IQR Method)
    print("[INFO] Menangani outlier...")
    numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

    # Pastikan target tidak ikut dibuang
    if TARGET_COLUMN in numerical_cols:
        numerical_cols.remove(TARGET_COLUMN)

    for col in numerical_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        
        df = df[(df[col] >= lower) & (df[col] <= upper)]

    print(f"Ukuran setelah outlier removal: {df.shape}")

    # 4. Encoding & Scaling
    print("[INFO] Melakukan Encoding dan Scaling...")
    
    # Pisahkan Fitur dan Target
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Encoding Kolom Kategorikal (Fitur)
    cat_cols = X.select_dtypes(include=['object']).columns
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    # Scaling Kolom Numerikal (Fitur)
    num_cols = X.select_dtypes(include=['float64', 'int64']).columns
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    # Gabungkan kembali
    df_clean = pd.concat([X, y], axis=1)
    
    # Encode Target jika dia string/object
    if df_clean[TARGET_COLUMN].dtype == 'object':
        le = LabelEncoder()
        df_clean[TARGET_COLUMN] = le.fit_transform(df_clean[TARGET_COLUMN])
        print(f"Target '{TARGET_COLUMN}' berhasil di-encode.")

    print("[INFO] Preprocessing selesai.")
    return df_clean

if __name__ == "__main__":
    print("--- START AUTOMATION ---")

    processed_df = preprocess_data(INPUT_PATH)
    
    if processed_df is not None:
        # Simpan
        processed_df.to_csv(OUTPUT_PATH, index=False)
        print(f"[SUCCESS] Data tersimpan di: {OUTPUT_PATH}")
        
        # Validasi
        print("\nCek 5 Baris Teratas:")
        print(processed_df.head())
    else:
        print("[FAILED] Proses gagal.")