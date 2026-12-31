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


FP8_MANIFEST = """
chat_template.json 5497 2c1437f11fc16ab501b984c000f6e291c599f0d28d2c9c6bf2c4533e65429b42
config.json 12037 48bc97743d741920de3455f7a6f0a807b0c3ae692e662a0864f188ca528f92b2
generation_config.json 241 a8aeb4072b54a2b54755557cad7f2dddc9f99ea858a6eccd704731180b788592
model-00001-of-00002.safetensors 5366863440 39c3e38447b0fe8b94c95a01a6b3f1171f1db2a4a6e03ccf55e3b6c0c5f07a44
model-00002-of-00002.safetensors 654372016 ece22ccb44f97514a08b5bf10513530e0928f2e9bc93c7dc0efe8e18796fe4d9
model.safetensors.index.json 91517 94c659b1e64a2e3f23e83e6392ee0961152902e7871da74e867c1bd826e2a761
preprocessor_config.json 336 6a970fd06f30e6943b3e2c14d5d3b42d49b06cf99b99103d56689bef462d90f8
tokenizer.json 10179867 ba85e4e5222d9f53d4bd00b303ef7e9743c8ac3d07e3c23f8498dbe17baa9a2d
tokenizer_config.json 10868 c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399
video_preprocessor_config.json 331 e203bc065dfcd75226838b8e937d624bec8f0eb6ef6630a397e9a675f2873ea6
vocab.json 4957462 7a0cfa95c65792d7510205839f80cfd8a3c8f6b1fdad5132d95cee481800374d
"""

REVISIONS = {
    "Qwen3-VL-4B-Instruct": "0196dc7bb23f3c742616147c3254d0e4f1207787",
    "Qwen3-VL-4B-Instruct-FP8": "a8337bdd00ecd3e8670101db7912ca778f84efa1",
}


class File(Resource):
    @property
    def url(self):
        return f"https://modelscope.cn/models/Qwen/{self.repo}/resolve/{REVISIONS[self.repo]}/{self.path}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--precision",
        choices=["bf16", "fp8"],
        default=os.environ.get("TAGGER_PRECISION", "bf16"),
    )
    args = parser.parse_args()
    if args.precision == "fp8":
        MODEL += "-FP8"
        MANIFEST = FP8_MANIFEST
    elif args.precision != "bf16":
        parser.error("unexpected precision")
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
