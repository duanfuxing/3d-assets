import hashlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import requests

from asset_service import weights as dm


class Downloads(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = b"weight-data"
        self.item = dm.Resource(
            dm.QUICK,
            "test/model.bin",
            len(self.data),
            hashlib.sha256(self.data).hexdigest(),
        )
        self.final = self.root / self.item.relative
        self.final.parent.mkdir(parents=True)
        self.part = self.final.with_name("model.bin.part")
        self.session = Mock()

    def response(self, body, code=200, headers=None):
        r = Mock(url=self.item.url, status_code=code, headers=headers or {})

        def chunks(chunk_size):
            for chunk in body:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

        r.iter_content = chunks
        r.__enter__ = Mock(return_value=r)
        r.__exit__ = Mock(return_value=False)
        return r

    def test_manifest(self):
        self.assertEqual(len(dm.select("quick")), 4)
        self.assertEqual(len(dm.select("fine")), 2)
        self.assertEqual(len(set(x.relative for x in dm.FILES)), 6)
        self.assertEqual(sum(x.size for x in dm.FILES), 11596388449)
        for x in dm.FILES:
            self.assertRegex(
                x.url,
                r"^https://modelscope.cn/models/Tencent-Hunyuan/[^/]+/resolve/[0-9a-f]{40}/",
            )
            self.assertRegex(x.sha256, r"^[0-9a-f]{64}$")

    def test_skip_and_offline(self):
        self.final.write_bytes(self.data)
        dm.install(self.session, self.root, self.item)
        self.session.get.assert_not_called()
        dm.verify(self.root, [self.item])
        self.final.write_bytes(b"x" * self.item.size)
        with self.assertRaises(ValueError):
            dm.verify(self.root, [self.item])

    @patch("asset_service.weights.time.sleep")
    def test_resume(self, sleep):
        self.session.get.side_effect = [
            self.response([self.data[:4], requests.Timeout()]),
            self.response(
                [self.data[4:]],
                206,
                {"Content-Range": "bytes 4-10/11", "Content-Length": "7"},
            ),
        ]
        dm.install(self.session, self.root, self.item)
        self.assertEqual(
            self.session.get.call_args.kwargs["headers"]["Range"], "bytes=4-"
        )
        self.assertEqual(self.final.read_bytes(), self.data)
        self.assertFalse(self.part.exists())

    def test_range_ignored(self):
        self.part.write_bytes(b"wrong")
        self.session.get.return_value = self.response([self.data])
        dm.install(self.session, self.root, self.item)
        self.assertEqual(self.final.read_bytes(), self.data)

    def test_reject_wrong_range(self):
        self.part.write_bytes(b"wei")
        self.session.get.return_value = self.response(
            [b"garbage"], 206, {"Content-Range": "bytes 0-6/11"}
        )
        with self.assertRaises(RuntimeError):
            dm.install(self.session, self.root, self.item, attempts=1)
        self.assertFalse(self.final.exists())
        self.assertEqual(self.part.read_bytes(), b"wei")

    def test_corruption_cannot_replace(self):
        self.final.write_bytes(b"previous")
        self.session.get.return_value = self.response([b"x" * self.item.size])
        with self.assertRaises(RuntimeError):
            dm.install(self.session, self.root, self.item, attempts=1)
        self.assertEqual(self.final.read_bytes(), b"previous")
        self.assertFalse(self.part.exists())

    def test_complete_partial(self):
        self.part.write_bytes(self.data)
        dm.install(self.session, self.root, self.item)
        self.session.get.assert_not_called()
        self.assertEqual(self.final.read_bytes(), self.data)

    @unittest.skipUnless(
        os.getenv("CHECK_MODELSCOPE") == "1", "opt in to live requests"
    )
    def test_public_files(self):
        with requests.Session() as session:
            for item in dm.FILES:
                with self.subTest(path=item.path):
                    if item.path.endswith(".yaml"):
                        dm.install(session, self.root, item)
                        dm.verify(self.root, [item])
                    else:
                        with session.get(
                            item.url,
                            headers={
                                "Range": "bytes=0-1023",
                                "Accept-Encoding": "identity",
                            },
                            stream=True,
                            timeout=(15, 60),
                        ) as r:
                            self.assertEqual(r.status_code, 206)
                            self.assertEqual(
                                r.headers.get("Content-Range"),
                                f"bytes 0-1023/{item.size}",
                            )
                            self.assertEqual(len(r.content), 1024)


if __name__ == "__main__":
    unittest.main()
