import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__" and len(sys.argv) < 3:
    env = {k: os.environ[k] for k in ("API_KEY", "API_PORT", "PATH", "OPS_TOKEN")}
    subprocess.run(
        ["../hydual/qa/bin/python", "deploy/browser.py", "run", "qa"],
        env=env,
        check=True,
    )
    sys.exit()
from playwright.sync_api import sync_playwright

root = Path(Path("../hydual/cache/browser").read_text())
base = "http://127.0.0.1:" + os.environ["API_PORT"] + "/"
with tempfile.TemporaryDirectory(prefix="asset-ui-") as tmp:
    home = Path(tmp) / "home"
    home.mkdir(mode=0o700)
    os.chown(home, 65534, 65534)
    os.chmod(tmp, 0o711)
    exe = Path(tmp) / "start"
    exe.write_text(
        "#!/bin/sh\nexec /usr/bin/setpriv --reuid=65534 --regid=65534 --clear-groups env -i PATH=/usr/bin:/bin LANG=C.UTF-8 HOME="
        + str(home)
        + " LD_LIBRARY_PATH="
        + str(root)
        + " "
        + str(root)
        + '/chromium "$@" --user-data-dir='
        + str(home)
        + "/profile\n"
    )
    exe.chmod(0o755)
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            downloads_path=str(home),
            headless=True,
            executable_path=str(exe),
            args=[
                "--no-sandbox",
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
                "--disable-dev-shm-usage",
            ],
        )
        p = b.new_page(viewport={"width": 1260, "height": 820})
        p.route(
            "**/*",
            lambda r: r.continue_()
            if r.request.url.startswith((base, "blob:", "data:"))
            or (r.request.resource_type == "image" and "/3d-assets/" in r.request.url)
            else r.abort(),
        )
        errs = []
        p.on("pageerror", lambda e: errs.append(e.name + " " + e.message[:100]))
        p.goto(base)

        def login():
            p.fill("#token", os.environ["API_KEY"])
            p.click("#access button")
            p.wait_for_selector("#desk", timeout=10000)

        login()
        if sys.argv[1] == "correction":
            p.wait_for_selector("#correct")
            p.wait_for_function(
                "document.querySelector('#viewer').loaded===true", timeout=30000
            )
            p.fill("#editDescription", "训练用球")
            p.click("#edit button:not([type])")
            p.wait_for_function(
                "document.querySelector('#edit button').disabled===false"
            )
            p.click("#correct")
            p.set_viewport_size({"width": 390, "height": 844})
            p.fill("#labelFields [name=name]", "皮球")
            p.fill("#labelFields [name=aliases]", "橡胶球，训练球")
            assert p.evaluate("document.body.scrollWidth") <= 390
            p.click("#correction button.blue")
            p.wait_for_function(
                "document.querySelector('#tagHeading').textContent.includes('人工校正')"
            )
            assert not p.locator("#tagAction").is_visible()
            assert "训练球" in p.locator("#autoLabels").inner_text()
            p.goto(base + "admin")
            p.fill("#login input", os.environ["OPS_TOKEN"])
            p.click("#login button")
            p.wait_for_selector("#tags p")
            assert "完成 1" in p.locator("#tags").inner_text()
            assert not errs, errs
            b.close()
            print("correction, mobile width, preview and admin OK", flush=True)
            sys.exit(0)
        p.set_input_files(
            "#file",
            {
                "name": "demo.png",
                "mimeType": "image/png",
                "buffer": Path("../hydual/samples/demo.png").read_bytes(),
            },
        )
        import json
        import urllib.request

        req = urllib.request.Request(
            base + "v1/assets/" + Path("var/demo.id").read_text().strip(),
            headers={"Authorization": "Bearer " + os.environ["API_KEY"]},
        )
        with urllib.request.urlopen(req) as r:
            seed = json.load(r)["versions"][0]["manifest"]["config"]["seed"]
        p.fill("[name=seed]", str(seed))
        p.fill("[name=height_m]", "0.65")
        p.click("#generate")
        p.wait_for_timeout(2300)
        print(
            "form",
            p.locator("#taskStatus").inner_text(),
            p.locator("#msg").inner_text(),
            errs,
            flush=True,
        )

        def loaded():
            p.wait_for_selector("#save", timeout=19000)
            p.wait_for_function(
                "document.querySelector('#viewer').loaded===true", timeout=20000
            )
            p.wait_for_timeout(450)
            print(
                "preview",
                p.locator("#taskStatus").inner_text(),
                p.locator("#info").inner_text(),
                flush=True,
            )
            assert (
                p.evaluate("document.querySelector('#viewer').getDimensions().y") > 0.64
            )

        loaded()
        assert p.locator("#versions button").count() == 2
        for mode in ["精细版", "快速版"]:
            old = p.locator("#save").get_attribute("href")
            p.get_by_role("button", name=mode, exact=True).click()
            p.wait_for_function(
                "old=>document.querySelector('#save').href!==old", arg=old
            )
            loaded()
        with p.expect_download() as download:
            p.click("#save")
        assert download.value.path().read_bytes()[:4] == b"glTF"
        p.mouse.move(720, 284)
        p.mouse.down()
        p.mouse.move(800, 316, steps=8)
        p.mouse.up()
        p.reload()
        login()
        loaded()
        p.set_viewport_size({"width": 390, "height": 810})
        p.wait_for_function(
            "document.querySelector('#strip').naturalWidth===1280", timeout=15000
        )
        assert p.evaluate("document.body.scrollWidth") <= 390
        print("download, reload, mobile and views OK, errors", errs)
        assert not errs
        p.fill("#search", "验收")
        p.click("#find")
        p.wait_for_selector("#assets button")
        p.locator("#assets button").first.click()
        p.wait_for_function(
            "document.querySelector('#title').textContent.includes('精细版')"
        )
        p.fill("#tags", "测试, 预览")
        p.click("#edit button[type=submit], #edit button:not([type])")
        p.wait_for_function(
            "document.querySelector('#assets').textContent.includes('预览')"
        )
        p.set_input_files(
            "#file",
            [
                {
                    "name": name + ".png",
                    "mimeType": "image/png",
                    "buffer": Path("../hydual/samples/demo.png").read_bytes(),
                }
                for name in ["one", "two"]
            ],
        )
        p.fill("[name=seed]", str(seed))
        p.fill("[name=height_m]", "0.65")
        submitted = []
        p.on(
            "response",
            lambda r: submitted.append(r.status)
            if r.url == base + "v1/tasks" and r.request.method == "POST"
            else None,
        )
        p.click("#generate")
        p.wait_for_function(
            "!document.querySelector('#generate').disabled", timeout=25000
        )
        assert submitted == [200, 200], submitted
        print("batch upload OK")
        p.goto(base + "admin")
        p.fill("input", os.environ["OPS_TOKEN"])
        p.click("#login button")
        p.wait_for_selector("#nodes meter")
        assert p.locator("#nodes meter").first.evaluate("(el)=>el.max") > 20000
        assert not errs
        print("library, tags and admin telemetry OK")
        b.close()
