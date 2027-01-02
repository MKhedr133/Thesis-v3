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
    # Drafts belong to one session and one explanation method.
    page.select_option("#participant", "P07")
    page.locator("#rationale").fill("Test note")
    page.locator("#next-stage").select_option(index=1)
    page.locator("#tab-sugeno").press("ArrowLeft")
    assert page.locator("#rationale").input_value() == ""
    page.locator("#fit-path").click()
    page.locator("#cd-rule-list summary").first.click()
    page.wait_for_selector("#cd-tree .route-match", state="attached")
    page.locator("#tab-mamdani").press("ArrowRight")
    assert page.locator("#rationale").input_value() == "Test note"
    assert page.locator("#next-stage").input_value()
    page.select_option("#participant", "P06")
    assert page.locator("#rationale").input_value() == ""
    page.select_option("#participant", "P07")
    assert page.locator("#rationale").input_value() == "Test note"
    page.get_by_text("How much does it belong to each cluster?", exact=True).wait_for()
    page.locator('[data-centre="1"]').press("Enter")
    assert page.locator("#cd-calculation .linked").inner_text().startswith("Cluster 2")
    page.click("#tab-regression")
    page.locator("#waterfall rect[data-feature]").first.click()
    assert page.locator("#measurement-rows .linked").count() == 1
    page.click("#reset-comparison")
    assert page.locator("#shap-stage-filter").input_value() == page.locator("#stage").input_value()
    for width in [390, 1024]:
        page.set_viewport_size({"width": width, "height": 800})
        for tab in ["regression", "mamdani", "sugeno"]:
            page.click("#tab-" + tab)
            overflow = page.evaluate("document.documentElement.scrollWidth - innerWidth")
            assert overflow <= 1, (width, tab, overflow)
    assert not errors, errors
    b.close()
