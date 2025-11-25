import requests
import zipfile
import io
import os

url = "https://github.com/Explore-AI/Public-Data/raw/master/Maji_Ndogo/modules.zip"
print(f"Downloading from {url}...")
r = requests.get(url)
if r.status_code == 200:
    print("Download successful. Extracting...")
    z = zipfile.ZipFile(io.BytesIO(r.content))
    z.extractall(".")
    print("Extraction complete.")
    print("Files in directory:")
    print(os.listdir("."))
else:
    print(f"Failed to download. Status code: {r.status_code}")
