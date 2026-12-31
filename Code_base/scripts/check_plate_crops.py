"""Check plate_crop evidence from the latest run."""
import sqlite3

conn = sqlite3.connect('D:/projects/Helmet-detection/runtime_data/database/violations.db')
cursor = conn.cursor()

cursor.execute("SELECT e.event_id, e.file_path FROM evidence e JOIN violations v ON e.event_id = v.event_id "
               "WHERE v.timestamp >= '2026-12-03T23:00' AND e.evidence_type='plate_crop' LIMIT 10")
rows = cursor.fetchall()
print('plate_crop rows from latest run:', len(rows))
for r in rows:
    print(' ', r)

conn.close()
