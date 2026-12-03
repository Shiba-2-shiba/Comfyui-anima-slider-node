"""Open a running native ComfyUI in Playwright and import the bundled workflow.

Test-only prerequisites: Playwright and Chromium; no model files are needed.
Usage: python tests/comfy_browser_smoke.py http://127.0.0.1:18189 /usr/bin/chromium
"""
import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright

fixture = json.loads((Path(__file__).resolve().parents[1] / "workflows/anima_2_9b_slider_training.json").read_text())
url = sys.argv[1]
browser_path = sys.argv[2] if len(sys.argv) > 2 else None

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=browser_path, args=["--no-sandbox"])
    page = browser.new_page()
    page.on("pageerror", lambda error: print("Browser error:", error))
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_function("() => Boolean(window.comfyAPI?.app?.app)", timeout=45000)
    page.wait_for_function("""() => {
        const app = window.comfyAPI.app.app;
        return Boolean(app.graph && app.canvas && app.extensions?.some(e => e.name === "AnimaSlider.PromptLoraName"));
    }""", timeout=45000)
    page.evaluate("""async (workflow) => {
        const app = window.comfyAPI.app.app;
        const saved = workflow.nodes.find(n => n.type.startsWith("ComfyuiAnimaSliderTrainLora"));
        if (!saved) throw new Error("training node missing from fixture");
        await app.handleFile(new File([JSON.stringify(workflow)], "anima_2_9b_slider_training.json", { type: "application/json" }), "file", { deferWarnings: true });
    }""", fixture)
    node_data = next(n for n in fixture["nodes"] if n["type"].startswith("ComfyuiAnimaSliderTrainLora"))
    outcome = page.wait_for_function("""(saved) => {
        const app = window.comfyAPI.app.app;
        const node = app.graph?.getNodeById(saved.id);
        if (node?.type !== saved.type) return null;
        const output = node.widgets.find(w => w.name === "output_lora_prefix");
        const prompt = node.widgets.find(w => w.name === "prompt_yaml");
        const before = output.value;
        const values = typeof prompt.options.values === "function" ? prompt.options.values() : prompt.options.values;
        const next = values.find(value => value !== prompt.value);
        if (!next) return { type: node.type, error: "no alternative prompt" };
        prompt.value = next;
        prompt.callback(next);
        return { type: node.type, before, after: output.value };
    }""", arg=node_data, timeout=15000).json_value()
    assert not outcome.get("error"), outcome
    assert outcome["before"] in node_data["widgets_values"], outcome
    assert outcome["after"].startswith("loras/") and outcome["after"] != outcome["before"], outcome
    print("Native frontend workflow and name switch passed:", outcome)
    browser.close()
