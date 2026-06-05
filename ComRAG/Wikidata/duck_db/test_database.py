import time
import duckdb
from config import base_folder, db_path

conn = duckdb.connect(db_path)

def benchmark_queries():
    # ------------------------
    # 1️⃣ Single-column index query
    # ------------------------
    print("\n=== Single-column index queries ===")
    
    # qlabels.qid
    sample_qid = 'Q42'
    start = time.time()
    res = conn.execute("SELECT * FROM qlabels WHERE qid = ?", (sample_qid,)).fetchall()
    end = time.time()
    print(f"qlabels WHERE qid={sample_qid}: {len(res)} rows, {end-start:.6f}s")

    # plabels.pid
    sample_pid = 'P1343'
    start = time.time()
    res = conn.execute("SELECT * FROM plabels WHERE pid = ?", (sample_pid,)).fetchall()
    end = time.time()
    print(f"plabels WHERE pid={sample_pid}: {len(res)} rows, {end-start:.6f}s")

    # ------------------------
    # 2️⃣ Composite index query
    # ------------------------
    print("\n=== Composite index queries ===")
    
    # qtriples (qid_head, pid)
    start = time.time()
    res = conn.execute(
        "SELECT * FROM qtriples WHERE qid_head = ? AND pid = ?", 
        (sample_qid, sample_pid)
    ).fetchall()
    end = time.time()
    print(f"qtriples WHERE qid_head={sample_qid} AND pid={sample_pid}: {len(res)} rows, {end-start:.6f}s")

    # vtriples (qid, pid)
    sample_qid = 'Q8'
    sample_pid = 'P973'
    start = time.time()
    res = conn.execute(
        "SELECT * FROM vtriples WHERE qid = ? AND pid = ?",
        (sample_qid, sample_pid)
    ).fetchall()
    end = time.time()
    print(f"vtriples WHERE qid={sample_qid} AND pid={sample_pid}: {len(res)} rows, {end-start:.6f}s")

    # etriples (pid, mid)
    sample_pid = 'P7902'
    sample_mid = '119510928'
    start = time.time()
    res = conn.execute(
        "SELECT * FROM etriples WHERE pid = ? AND mid = ?",
        (sample_pid, sample_mid)
    ).fetchall()
    end = time.time()
    print(f"etriples WHERE pid={sample_pid} AND mid={sample_mid}: {len(res)} rows, {end-start:.6f}s")

    # ------------------------
    # 3️⃣ Join query
    # ------------------------
    print("\n=== Join queries ===")

    # qtriples + qlabels
    start = time.time()
    res = conn.execute(
        """
        SELECT qt.qid_head, qt.pid, qt.qid_tail, ql.label
        FROM qtriples qt
        JOIN qlabels ql ON qt.qid_head = ql.qid
        WHERE qt.qid_head = ?
        """, (sample_qid,)
    ).fetchall()
    end = time.time()
    print(f"Join qtriples+qlabels for qid_head={sample_qid}: {len(res)} rows, {end-start:.6f}s")

    # vtriples + plabels
    sample_qid = 'Q1868'
    start = time.time()
    res = conn.execute(
        """
        SELECT vt.qid, vt.pid, vt.value, ql.label
        FROM vtriples vt
        JOIN qlabels ql ON vt.qid = ql.qid
        WHERE vt.qid = ?
        """, (sample_qid,)
    ).fetchall()
    end = time.time()
    print(f"Join vtriples+qlabels for qid={sample_qid}: {len(res)} rows, {end-start:.6f}s")

    # etriples + plabels
    sample_pid = 'Q1868'
    start = time.time()
    res = conn.execute(
        """
        SELECT et.qid, et.pid, et.mid, ql.label
        FROM etriples et
        JOIN qlabels ql ON et.qid = ql.qid
        WHERE et.qid = ?
        """, (sample_pid,)
    ).fetchall()
    end = time.time()
    print(f"Join etriples+qlabels for qid={sample_pid}: {len(res)} rows, {end-start:.6f}s")


# Run tests
benchmark_queries()