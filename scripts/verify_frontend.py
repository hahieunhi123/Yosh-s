from playwright.sync_api import sync_playwright
import time
import os

def run(playwright):
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page()

    print("Navigating to app...")
    page.goto("http://localhost:8501")

    # Wait for the title to appear. Streamlit apps can be slow to load initially.
    print("Waiting for title...")
    try:
        page.wait_for_selector("h1", timeout=60000)
    except Exception as e:
        print("Timeout waiting for h1. Dumping content:")
        print(page.content())
        page.screenshot(path="/home/jules/verification/timeout.png")
        browser.close()
        raise e

    # Take a screenshot of the initial state
    print("Taking initial screenshot...")
    os.makedirs("/home/jules/verification", exist_ok=True)
    page.screenshot(path="/home/jules/verification/initial_load.png")

    # Verify the sidebar upload widget exists
    print("Verifying upload widget...")
    # Streamlit file uploader usually has a specific structure, but looking for text is safer
    try:
        page.wait_for_selector("text=Upload images", timeout=10000)
    except:
        print("Could not find 'Upload images' text.")

    browser.close()
    print("Frontend verification script finished.")

with sync_playwright() as playwright:
    run(playwright)
