"""Final summary of the completed pipeline run with all plate fixes."""
import sqlite3

conn = sqlite3.connect('D:/projects/Helmet-detection/runtime_data/database/violations.db')
cursor = conn.cursor()

# Latest run window (started ~23:21 today)
cursor.execute("SELECT plate_association_status, COUNT(*) FROM violations "
               "WHERE timestamp >= '2026-12-03T23:20' GROUP BY plate_association_status")
print('=== Latest run (23:20+) association status ===')
for row in cursor.fetchall():
    print(' ', row)

# plate_crop evidence for latest run
cursor.execute("SELECT COUNT(*) FROM evidence e JOIN violations v ON e.event_id = v.event_id "
               "WHERE v.timestamp >= '2026-12-03T23:20' AND e.evidence_type='plate_crop'")
print('\nplate_crop evidence rows (latest run):', cursor.fetchone()[0])

# Details of non-none violations
cursor.execute("SELECT event_id, track_id, plate_association_status, plate_confidence "
               "FROM violations WHERE timestamp >= '2026-12-03T23:20' "
               "AND plate_association_status != 'none'")
print('\n=== Non-none violations in latest run ===')
for row in cursor.fetchall():
    print(' ', row)

# Track IDs with confirmed/ambiguous - check for repeats
conn.close()
