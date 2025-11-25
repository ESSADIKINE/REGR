import os
file_path = 'Maji_Ndogo_farm_survey_small.db'
if os.path.exists(file_path):
    print(f"File {file_path} exists.")
    print(f"Size: {os.path.getsize(file_path)} bytes")
else:
    print(f"File {file_path} does not exist.")
