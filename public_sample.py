"""Stream the publisher's versioned gzip into disposable storage."""

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from hashlib import sha256
import subprocess
import sys
import shutil

REV = "2424920019e49d52d72c13ac1143ec5d53af276b"
URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/"
    + REV
    + "/criteo-research-uplift-v2.1.csv.gz"
)
ROOT = Path(__file__).resolve().parent


def main():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        digest = sha256()
        with (
            urlopen(URL, timeout=120) as remote,
            (folder / "trial.csv.gz").open("wb") as out,
        ):
            if not remote.geturl().startswith("https://"):
                raise ValueError("Use a secure source")
            while block := remote.read(1024 * 512):
                if out.tell() + len(block) > 1024**3:
                    raise ValueError("Unexpected download size")
                digest.update(block)
                out.write(block)
        subprocess.run(
            [sys.executable, str(ROOT / "run.py"), "--criteo", "trial.csv.gz"],
            check=True,
            cwd=folder,
        )
        dest = ROOT / "reports" / "public"
        dest.mkdir(parents=True, exist_ok=True)
        report = folder / "reports"
        shutil.copyfile(report / "chart.png", dest / "chart.png")
        source = (
            "\n## Source\n\nDiemert et al., A Large Scale Benchmark for Uplift Modeling, AdKDD 2018. "
            "[Criteo v2.1](https://huggingface.co/datasets/criteo/criteo-uplift) uniform sample of 500,000 rows. "
            "This example report uses [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). "
            "The publisher sampled the data. Do not project the magnitude onto a real campaign.\n\n"
            f"Archive SHA-256 `{digest.hexdigest()}`\n"
        )
        (dest / "results.md").write_text(
            (report / "results.md").read_text(encoding="utf8") + source, encoding="utf8"
        )


if __name__ == "__main__":
    main()
