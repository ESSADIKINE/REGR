import requests
import os

url = "https://github.com/Explore-AI/Public-Data/raw/master/Maji_Ndogo/Maji_Ndogo_farm_survey_small.db"
print(f"Downloading DB from {url}...")
r = requests.get(url)
if r.status_code == 200:
    with open("Maji_Ndogo_farm_survey_small.db", "wb") as f:
        f.write(r.content)
    print(f"Download complete. Size: {os.path.getsize('Maji_Ndogo_farm_survey_small.db')} bytes")
else:
    print(f"Failed to download. Status code: {r.status_code}")
