import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

def load_and_preprocess_data(filepath):
    print("Memuat dataset...")
    df = pd.read_csv(filepath)
    
    # Menangani missing values
    # Menghapus baris yang memiliki nilai kosong agar model tidak error
    initial_shape = df.shape
    df = df.dropna()
    print(f"Data awal: {initial_shape[0]} baris. Data setelah dropna: {df.shape[0]} baris.")
    
    # Memisahkan fitur (X) dan target (y)
    X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    y = df['label']
    
    # Pembagian data latih dan uji
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Pra-pemrosesan 
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_and_optimize_model(X_train, y_train):
    print("Memulai pelatihan dan optimasi model (Hyperparameter Tuning)...")
    rf = RandomForestClassifier(random_state=42)
    
    # Optimasi (Hyperparameter Tuning)
    param_grid = {
        'n_estimators': [50, 100],      # Jumlah pohon
        'max_depth': [None, 10, 20],    # Kedalaman maksimal pohon
    }
    
    # Menggunakan GridSearchCV untuk mencari parameter 
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Parameter Terbaik Ditemukan: {grid_search.best_params_}")
    return grid_search.best_estimator_

def main():
    # Menggunakan pathlib untuk filepath 
    base_dir = Path(__file__).parent
    data_path = base_dir / 'data' / 'crop_data.csv'
    model_dir = base_dir / 'models'
    
    # Membuat folder models jika belum ada
    model_dir.mkdir(parents=True, exist_ok=True)
    
    if not data_path.exists():
        print(f"ERROR: File dataset tidak ditemukan di {data_path}")
        return

    #  Persiapan Data
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(data_path)
    
    #  Pelatihan & Optimasi Model
    best_model = train_and_optimize_model(X_train, y_train)
    
    #  Menampilkan Accuracy dan F1-Score
    print("\n--- HASIL EVALUASI MODEL ---")
    y_pred = best_model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    print(f"Accuracy Score : {acc * 100:.2f}%")
    print(f"F1-Score       : {f1_macro * 100:.2f}%")
    print("\nLaporan Klasifikasi Lengkap:\n", classification_report(y_test, y_pred))
    
    # 4. [EVALUASI TUGAS]: Penyimpanan Model
    joblib.dump(best_model, model_dir / 'crop_model.pkl')
    joblib.dump(scaler, model_dir / 'scaler.pkl')
    print(f"Model dan Scaler berhasil disimpan ke direktori '{model_dir}'.")

if __name__ == "__main__":
    main()