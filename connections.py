import subprocess
import time
import requests

ESP32_IP  = "192.168.4.1"
ESP32_URL = f"http://{ESP32_IP}/cmd"
SSID      = "MyEsp32"

def get_current_ssid() -> str:
    try:
        result = subprocess.run(
            ["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi"],
            capture_output=True, text=True
        )
        for line in result.stdout.splitlines():
            if line.startswith("yes:"):
                return line.split(":")[1].strip()
    except Exception:
        pass
    return ""

def connect_to_esp32(retries: int = 20, delay: float = 3.0) -> bool:
    """
    Wait for the Jetson to connect to the ESP32 AP.
    Retries every `delay` seconds up to `retries` times.
    """
    print(f"📡 Waiting for connection to '{SSID}'...")

    for attempt in range(1, retries + 1):
        current = get_current_ssid()

        if current == SSID:
            print(f"✅ Connected to '{SSID}'")

            # Also verify the ESP32 HTTP server is actually up
            if ping_esp32():
                return True
            else:
                print("   WiFi connected but ESP32 server not responding yet...")

        else:
            print(f"   [{attempt}/{retries}] Currently on '{current or 'none'}' — trying to connect...")
            subprocess.run(
                ["nmcli", "connection", "up", SSID],
                capture_output=True
            )

        time.sleep(delay)

    print(f"❌ Could not connect to '{SSID}' after {retries} attempts.")
    return False

def ping_esp32(timeout: float = 2.0) -> bool:
    """Check the ESP32 web server is reachable."""
    try:
        r = requests.get(f"http://{ESP32_IP}/", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False

def send_command(cmd: str, cls: str = None, conf: float = None):
    try:
        params = {"val": cmd}
        if cls  is not None: params["cls"]  = cls
        if conf is not None: params["conf"] = f"{conf:.2f}"
        requests.get(ESP32_URL, params=params, timeout=1)
    except Exception:
        pass
