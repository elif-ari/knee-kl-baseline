from pathlib import Path
import shutil
import pandas as pd

# -----------------------
# Ayarlar
# -----------------------
BASE_DIR = Path(r'C:\ML_Projects\OSAIL_KL_Dataset')
DATA_DIR = BASE_DIR / 'data'

TRAIN_CSV = DATA_DIR / 'train.csv'
VAL_CSV   = DATA_DIR / 'val.csv'

YOLO_DIR = BASE_DIR / 'knee_yolo'
TRAIN_IMG_OUT = YOLO_DIR / 'images' / 'train'
VAL_IMG_OUT   = YOLO_DIR / 'images' / 'val'

N_TRAIN = 200
N_VAL   = 50
SEED    = 42

# -----------------------
# Klasörleri oluştur
# -----------------------
TRAIN_IMG_OUT.mkdir(parents=True, exist_ok=True)
VAL_IMG_OUT.mkdir(parents=True, exist_ok=True)

# -----------------------
# CSV yükle
# -----------------------
train_df = pd.read_csv(TRAIN_CSV)
val_df   = pd.read_csv(VAL_CSV)

print('Original train size:', len(train_df))
print('Original val size  :', len(val_df))

# -----------------------
# Rastgele örnek seç
# -----------------------
train_sample = train_df.sample(n=N_TRAIN, random_state=SEED).reset_index(drop=True)
val_sample   = val_df.sample(n=N_VAL, random_state=SEED).reset_index(drop=True)

print('Selected train:', len(train_sample))
print('Selected val  :', len(val_sample))

# -----------------------
# Kopyalama fonksiyonu
# -----------------------
def copy_images(df, out_dir, split_name):
    saved_rows = []

    for i, row in df.iterrows():
        src = Path(row['path'])

        if not src.exists():
            print(f'[{split_name}] Bulunamadi: {src}')
            continue

        dst = out_dir / src.name
        shutil.copy2(src, dst)

        saved_rows.append({
            'original_path': str(src),
            'copied_path': str(dst),
            'label': int(row['label']),
        })

        print(f'[{split_name}] Copied -> {dst.name}')

    return pd.DataFrame(saved_rows)

# -----------------------
# Görselleri kopyala
# -----------------------
train_map_df = copy_images(train_sample, TRAIN_IMG_OUT, 'train')
val_map_df   = copy_images(val_sample, VAL_IMG_OUT, 'val')

# -----------------------
# Mapping csv kaydet
# -----------------------
train_map_csv = YOLO_DIR / 'train_subset_mapping.csv'
val_map_csv   = YOLO_DIR / 'val_subset_mapping.csv'

train_map_df.to_csv(train_map_csv, index=False)
val_map_df.to_csv(val_map_csv, index=False)

print('\nSaved:')
print(train_map_csv)
print(val_map_csv)
print('\nDone.')