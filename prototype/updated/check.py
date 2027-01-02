from playwright.sync_api import sync_playwright
from pathlib import Path
import json, os

os.chdir(Path(__file__).resolve().parents[2] / "outputs/explainability")
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=os.getenv("CHROME"), args=["--disable-gpu"])
    page = b.new_page(viewport={"width": 1600, "height": 1000})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path("Auditory_interface.html").resolve().as_uri())
    print(errors, page.locator("#load-status").text_content(), flush=True)
    page.set_default_timeout(4000)
    d = json.loads(Path("updated.json").read_text())
    for x in d["cd"]["cases"]:
        page.select_option("#participant", x["example"])
        page.select_option("#stage", x["stage"])
        for tag in ["regression", "mamdani", "sugeno"]:
            page.click("#tab-" + tag)
            txt = page.locator("#" + tag + "-view").text_content()
            assert "Age group" in txt and "grab" not in txt.lower(), txt[:100]
            assert (
                abs(
                    float(page.locator("#prediction").text_content())
                    - x["originalPrediction"]
                )
                < 0.00051
            )
            if tag != "regression":
                val = page.locator("#cd-" + tag + "-scores").inner_text()
                assert (
                    abs(float(val.splitlines()[3]) - x[tag]["prediction"]) < 0.00051
                ), val
    print(errors)
    assert not errors
    b.close()
