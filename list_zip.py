import zipfile
with zipfile.ZipFile('modules.zip', 'r') as z:
    print(z.namelist())
