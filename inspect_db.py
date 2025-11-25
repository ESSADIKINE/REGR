import sqlite3
import pandas as pd

try:
    conn = sqlite3.connect('Maji_Ndogo_farm_survey_small.db')
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    print("Tables in DB:", tables)
    
    # Check if tables have data
    for table in tables:
        table_name = table[0]
        df = pd.read_sql_query(f"SELECT * FROM {table_name} LIMIT 5", conn)
        print(f"\nTable: {table_name}")
        print(df.head())
    conn.close()
except Exception as e:
    print(f"Error: {e}")
