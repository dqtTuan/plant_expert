"""Discover tomato images and split PlantVillage deterministically."""
import subprocess
from pathlib import Path

from sklearn.model_selection import train_test_split


PV_MAP = {
    'Tomato___Bacterial_spot': 'Bacterial_spot',
    'Tomato___Early_blight': 'Early_blight',
    'Tomato___Late_blight': 'Late_blight',
    'Tomato___Leaf_Mold': 'Leaf_Mold',
    'Tomato___Septoria_leaf_spot': 'Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite': 'Spider_mites',
    'Tomato___Target_Spot': 'Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus': 'Mosaic_virus',
    'Tomato___healthy': 'healthy',
}
PD_MAP = {
    'Tomato leaf bacterial spot': 'Bacterial_spot',
    'Tomato Early blight leaf': 'Early_blight',
    'Tomato leaf late blight': 'Late_blight',
    'Tomato mold leaf': 'Leaf_Mold',
    'Tomato Septoria leaf spot': 'Septoria_leaf_spot',
    'Tomato two spotted spider mites leaf': 'Spider_mites',
    'Tomato leaf yellow virus': 'Yellow_Leaf_Curl_Virus',
    'Tomato leaf mosaic virus': 'Mosaic_virus',
    'Tomato leaf': 'healthy',
}


def load_splits(data_dir: Path, *, seed: int, smoke: bool, kaggle_input: Path | None = None,
                allow_download: bool = False) -> tuple[list, list, list, list]:
    """Return PlantVillage train/validation/test splits and the external PlantDoc set."""
    PV_DIR = data_dir / 'PlantVillage-Dataset'
    PD_DIR = data_dir / 'PlantDoc-Dataset'
    on_kaggle = kaggle_input is not None and kaggle_input.is_dir()

    def kaggle_dataset(*sources):
        for owner, slug, folder in sources:
            for root in (kaggle_input / 'datasets' / owner / slug, kaggle_input / slug):
                if (root / folder).is_dir():
                    return root / folder
        owner, slug, folder = sources[0]
        handle = f'{owner}/{slug}'
        try:
            from kagglehub import dataset_download
        except ModuleNotFoundError as exc:
            raise RuntimeError(f'Chạy %pip install kagglehub hoặc dùng Add Input để gắn {handle}.') from exc
        print(f'Đang gắn dataset Kaggle: {handle}', flush=True)
        dataset_folder = Path(dataset_download(handle)) / folder
        if not dataset_folder.is_dir():
            raise FileNotFoundError(f'Dataset {handle} đã được gắn nhưng thiếu thư mục {dataset_folder}.')
        return dataset_folder

    if on_kaggle:
        pv_color = kaggle_dataset(
            ('emmarex', 'plantdisease', 'PlantVillage'),
            ('abdallahalidev', 'plantvillage-dataset', 'color'),
        )
        PD_DIR = kaggle_dataset(('abdulhasibuddin', 'plant-doc-dataset', 'PlantDoc-Dataset'))
    else:
        data_dir.mkdir(exist_ok=True)
        pv_color = PV_DIR / 'raw' / 'color'
        if not PV_DIR.exists() and allow_download:
            subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse',
                            'https://github.com/spMohanty/PlantVillage-Dataset.git', str(PV_DIR)], check=True)
        if allow_download and (PV_DIR / '.git').exists() and any(not (pv_color / folder).is_dir() for folder in PV_MAP):
            subprocess.run(['git', '-C', str(PV_DIR), 'sparse-checkout', 'set', '--cone',
                            *(f'raw/color/{folder}' for folder in PV_MAP)], check=True)

    def class_key(name):
        return ''.join(char for char in name.lower() if char.isalnum())

    # Hai bản PlantVillage dùng dấu gạch dưới và khoảng trắng khác nhau trong tên lớp.
    pv_folders = {class_key(path.name): path for path in pv_color.glob('Tomato*') if path.is_dir()}
    pv_items = []
    missing_folders = []
    for folder, cls in PV_MAP.items():
        p = pv_folders.get(class_key(folder), pv_color / folder)
        imgs = sorted(x for x in p.glob('*') if x.is_file() and x.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        if not imgs:
            missing_folders.append(folder)
        if smoke:
            imgs = imgs[:20]
        pv_items.extend([(str(x), cls) for x in imgs])

    if missing_folders:
        raise FileNotFoundError(
            f'Không tìm thấy ảnh PlantVillage tại {pv_color.resolve()} trong các lớp: {", ".join(missing_folders)}. '
            'Trên Kaggle, chọn Add Input và thêm emmarex/plantdisease hoặc abdallahalidev/plantvillage-dataset. '
            'Nếu dùng bản tải từ GitHub và dữ liệu tải dở, đổi tên thư mục PlantVillage-Dataset rồi chuẩn bị lại dữ liệu.'
        )
    print(f'PlantVillage: {pv_color.resolve()} ({len(pv_items)} ảnh)')

    if not on_kaggle and not PD_DIR.exists() and allow_download:
        subprocess.run(['git', 'clone', '--depth', '1',
                        'https://github.com/pratikkayal/PlantDoc-Dataset.git', str(PD_DIR)], check=True)

    pd_items = []
    for split_sub in ['train', 'test']:
        for folder, cls in PD_MAP.items():
            p = PD_DIR / split_sub / folder
            if p.exists():
                imgs = sorted(x for x in p.glob('*') if x.is_file() and x.suffix.lower() in ('.jpg', '.jpeg', '.png'))
                if smoke:
                    imgs = imgs[:5]
                pd_items.extend([(str(x), cls) for x in imgs])

    if not pd_items:
        raise FileNotFoundError(f'Không tìm thấy ảnh cà chua PlantDoc tại {PD_DIR}. Kiểm tra thư mục dữ liệu hoặc Add Input trên Kaggle.')
    print(f'PlantDoc: {PD_DIR.resolve()} ({len(pd_items)} ảnh)')

    labels = [c for _, c in pv_items]
    train_items, tmp_items = train_test_split(pv_items, test_size=0.30, stratify=labels, random_state=seed)
    val_items, test_items = train_test_split(tmp_items, test_size=0.50, stratify=[c for _, c in tmp_items], random_state=seed)
    print(f'Train: {len(train_items)}, Val: {len(val_items)}, Test: {len(test_items)}, PlantDoc: {len(pd_items)}')
    return train_items, val_items, test_items, pd_items
