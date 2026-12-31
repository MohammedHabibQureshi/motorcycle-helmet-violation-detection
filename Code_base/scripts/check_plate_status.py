"""Check plate association status across violations and evidence."""
import sqlite3

conn = sqlite3.connect('D:/projects/Helmet-detection/runtime_data/database/violations.db')
cursor = conn.cursor()

cursor.execute('SELECT plate_association_status, COUNT(*) FROM violations GROUP BY plate_association_status')
print('Association status counts:')
for row in cursor.fetchall():
    print(' ', row)

cursor.execute("SELECT COUNT(*) FROM evidence WHERE evidence_type='plate_crop'")
print('plate_crop evidence rows:', cursor.fetchone()[0])

# Most recent violations
cursor.execute('SELECT event_id, track_id, plate_association_status FROM violations ORDER BY rowid DESC LIMIT 10')
print('Recent violations:')
for row in cursor.fetchall():
    print(' ', row)

conn.close()
