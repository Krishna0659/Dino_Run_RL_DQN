import time
from playwright.sync_api import sync_playwright

def test_live_chrome():
    with sync_playwright() as p:
        print("Connecting to your running Chrome browser...")
        browser = p.chromium.connect_over_cdp("http://localhost:9222")
        
        
        context = browser.contexts[0]
        page = context.pages[0]
        
        print(f"Connected to tab: {page.title()}")
        print("Starting in 2 seconds... Look at your Chrome window!")
        time.sleep(2)
        
        
        page.bring_to_front()
        page.keyboard.press("Space")
        print("Jump sent!")
        
        time.sleep(1)
        
        try:
            is_crashed = page.evaluate("Runner.instance_.crashed")
            print(f"Is Dino crashed right now? {is_crashed}")
        except Exception as e:
            print("Could not read game state. Make sure you are on chrome://dino")

if __name__ == "__main__":
    test_live_chrome()