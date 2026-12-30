"""Install the pinned Qwen3-VL-4B-Instruct checkpoint from ModelScope."""

import argparse
import fcntl
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asset_service.weights import Resource, install, valid

MODEL = "Qwen3-VL-4B-Instruct"
MANIFEST = """
chat_template.json 5502 6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4
config.json 1505 edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d
generation_config.json 269 8469742d1fce0de951c8909b26a2c0c0d8490837ce476efb114da9e0cefc4d44
merges.txt 1671839 599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3
model-00001-of-00002.safetensors 4967229296 30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9
model-00002-of-00002.safetensors 3908490048 046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6
model.safetensors.index.json 64742 58a7841d7bff2548dd91577d216274a83cf1b500bc6a534b809d6c1b1707cf2b
preprocessor_config.json 390 27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516
tokenizer.json 7032403 a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7
tokenizer_config.json 10868 c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399
video_preprocessor_config.json 385 7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13
vocab.json 2776833 ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910
"""


class File(Resource):
    @property
    def url(self):
        return (
            f"https://modelscope.cn/models/Qwen/{self.repo}/resolve/master/{self.path}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ.get("TAGGER_ROOT") or "var/tagger/models")
    root.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session, (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for line in MANIFEST.strip().splitlines():
            name, size, digest = line.split()
            item = File(MODEL, name, int(size), digest)
            if args.verify:
                if not valid(root / item.relative, item):
                    raise SystemExit("invalid file " + name)
            else:
                install(session, root, item)
    print("Verified", MODEL)
