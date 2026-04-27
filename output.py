import requests

ESP32_URL = "http://192.168.4.1/cmd"

def send_command(cmd):
    try:
        response = requests.get(ESP32_URL, params={"val":cmd}, timeout=3)
        print(f"Sent '{cmd}' -> Status {response.status_code}")
    except requests.exceptions.Timeout:
        print("Error: ESP32 did not respond in time")
    except requests.exceptions.ConnectionError:
        print("Error: Could not reach ESP32")

if __name__=="__main__":
    import time

    send_command("blink")
    time.sleep(5)

    send_command("on")
    time.sleep(5)

    send_command("off")
