"""Materialize pinned upstream tomato images for the DVC training pipeline."""
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, TemporaryFile

from plant_expert.training.datasets import PD_MAP, PV_MAP

SOURCES = (
    ("spMohanty/PlantVillage-Dataset", "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a",
     [f"raw/color/{name}" for name in PV_MAP]),
    ("pratikkayal/PlantDoc-Dataset", "5467f6012d78d1c446145d5f582da6096f852ae8",
     [f"{split}/{name}" for split in ("train", "test") for name in PD_MAP]),
)


def export_plantdoc(checkout: Path, output: Path, folders: list[str]) -> None:
    """Read blobs without checking out paths that Windows cannot represent."""
    entries = subprocess.check_output(["git", "ls-tree", "-rz", "FETCH_HEAD"], cwd=checkout)
    images = []
    for entry in entries.split(b"\0")[:-1]:
        info, name = entry.split(b"\t", 1)
        _, kind, oid = info.split()
        path = PurePosixPath(name.decode("utf-8"))
        if kind == b"blob" and str(path.parent) in folders and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            images.append((oid, path))

    with TemporaryFile() as requests:
        requests.write(b"\n".join(oid for oid, _ in images) + b"\n")
        requests.seek(0)
        with subprocess.Popen(["git", "cat-file", "--batch"], cwd=checkout,
                              stdin=requests, stdout=subprocess.PIPE) as git:
            for index, (oid, path) in enumerate(images):
                header = git.stdout.readline().split()
                if len(header) != 3 or header[:2] != [oid, b"blob"]:
                    raise RuntimeError(f"Không đọc được ảnh PlantDoc {path}")
                size = int(header[2])
                payload = git.stdout.read(size)
                if len(payload) != size or git.stdout.read(1) != b"\n":
                    raise RuntimeError(f"Ảnh PlantDoc tải chưa đủ: {path}")
                destination = output / path.parent / f"{index:06d}{path.suffix.lower()}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
            if git.wait():
                raise RuntimeError("Git không xuất được dữ liệu PlantDoc.")


def main():
    output = Path("data/raw")
    with TemporaryDirectory() as tmp:
        for repository, revision, folders in SOURCES:
            name = repository.split("/")[1]
            checkout = Path(tmp) / name
            checkout.mkdir()
            subprocess.run(["git", "init", "--quiet"], cwd=checkout, check=True)
            subprocess.run(["git", "remote", "add", "origin", f"https://github.com/{repository}.git"],
                           cwd=checkout, check=True)
            if name == "PlantDoc-Dataset":
                subprocess.run(["git", "fetch", "--depth=1", "origin", revision], cwd=checkout, check=True)
                export_plantdoc(checkout, output / name, folders)
                continue
            subprocess.run(["git", "sparse-checkout", "set", "--cone", "--", *folders],
                           cwd=checkout, check=True)
            subprocess.run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", revision],
                           cwd=checkout, check=True)
            subprocess.run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=checkout, check=True)
            for folder in folders:
                if (checkout / folder).is_dir():
                    shutil.copytree(checkout / folder, output / name / folder)


if __name__ == "__main__":
    main()
