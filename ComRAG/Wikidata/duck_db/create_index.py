import os
import duckdb
import time
from config import base_folder, db_path

def main():
    start_time = time.time()
    print("Starting index creation process...")

    try:
        conn = duckdb.connect(db_path)
        print(f"Connected to database: {db_path}")

        # Define index list
        indexes = [
            # ("idx_label_qid", "qlabels", "qid"),
            # ("idx_label_qtext", "qlabels", "label")
            # ("idx_label_pid", "plabels", "pid"),
            # ("idx_label_ptext", "plabels", "label"),
            # ("idx_qtriples_qid", "qtriples", "qid_head"),
            # ("idx_qtriples_pid", "qtriples", "pid"),
            # ("idx_qtriples_value", "qtriples", "qid_tail"),
            # ("idx_qtriples_qid_pid", "qtriples", "qid_head, pid"),
            # ("idx_qtriples_pid_qid", "qtriples", "pid, qid_tail"),
            # ("idx_vtriples_qid", "vtriples", "qid"),
            # ("idx_vtriples_pid", "vtriples", "pid"),
            # ("idx_vtriples_value", "vtriples", "value"),
            # ("idx_vtriples_qid_pid", "vtriples", "qid, pid"),
            # ("idx_vtriples_pid_qid", "vtriples", "pid, value"),
            # ("idx_etriples_qid", "etriples", "qid"),
            # ("idx_etriples_pid", "etriples", "pid"),
            # ("idx_etriples_value", "etriples", "mid"),
            # ("idx_etriples_qid_pid", "etriples", "qid, pid"),
            # ("idx_etriples_pid_qid", "etriples", "pid, mid")
            # ("idx_wikilinks_qid", "wikilinks", "qid"),
            # ("idx_wikilinks_title", "wikilinks", "wiki_title")
            ("idx_descriptions_qid", "descriptions", "qid"),
            ("idx_descriptions_text", "descriptions", "description")
        ]

        # Create indexes
        for idx_name, table, column in indexes:
            print(f"Creating index {idx_name} on {table}({column})...")
            conn.execute(f"CREATE INDEX {idx_name} ON {table}({column});")
            print(f"Index {idx_name} created successfully.")

        print("All indexes created successfully.")

    except Exception as e:
        print(f"Error during index creation: {e}")
    finally:
        if 'conn' in locals():
            conn.close()
            print("Database connection closed.")

    end_time = time.time()
    print(f"Total index creation time: {end_time - start_time:.2f} seconds")

if __name__ == "__main__":
    main()