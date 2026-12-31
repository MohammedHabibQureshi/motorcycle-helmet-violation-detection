"""Check when plate-associated violations occurred (to confirm they're from the latest run)."""
import sqlite3

conn = sqlite3.connect('D:/projects/Helmet-detection/runtime_data/database/violations.db')
cursor = conn.cursor()

cursor.execute("SELECT event_id, track_id, plate_association_status, plate_confidence, timestamp FROM violations WHERE plate_association_status != 'none' ORDER BY timestamp DESC LIMIT 20")
print('Non-none violations:')
for row in cursor.fetchall():
    print(' ', row)

# Count violations in latest run window (today 21:00+)
cursor.execute("SELECT plate_association_status, COUNT(*) FROM violations WHERE timestamp >= '2026-12-03T21:00' GROUP BY plate_association_status")
print('\nLatest run (after 21:00 today):')
for row in cursor.fetchall():
    print(' ', row)

conn.close()
