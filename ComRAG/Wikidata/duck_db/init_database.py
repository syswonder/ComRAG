import os
import duckdb
import time
import glob
from config import base_folder, db_path

def import_jsonl_folder(conn, folder_paths, table_name, columns, mapping):
    """
    Import all JSONL files from the specified folders into a DuckDB table.
    :param conn: DuckDB connection
    :param folder_paths: Folder path list
    :param table_name: Table name
    :param columns: Column definitions, e.g. 'qid VARCHAR, alias VARCHAR'
    """
    # init script should enforce the configured schema each run
    conn.execute(f"""
    CREATE OR REPLACE TABLE {table_name} (
        {columns}
    )
    """)

    for folder_path in folder_paths:

        if not os.path.exists(folder_path):
            print(f"Folder {folder_path} does not exist.")
            continue

        json_pattern = os.path.join(folder_path, "*.jsonl")
        # check for jsonl files in the folder
        files = glob.glob(json_pattern)
        if not files:
            print(f"No jsonl files found in {folder_path}. Skipping.")
            continue

        print(f"Importing {json_pattern} into {table_name} ...", flush=True)

        conn.execute(f"""
            INSERT INTO {table_name}
            SELECT {mapping}
            FROM read_json_auto('{json_pattern}')
        """)

        print(f"Finished importing {folder_path}", flush=True)

def main():
    start_time = time.time()
    # -----------------------------
    # Connect to DuckDB
    # -----------------------------
    conn = duckdb.connect(db_path)

    # -----------------------------
    # Define folders, tables, and columns
    # -----------------------------
    folder_configs = {
        # 'qlabels': {
        #     'folders': [os.path.join(base_folder, 'labels')],
        #     'columns': 'qid VARCHAR, label VARCHAR',
        #     'mapping': '*'
        # }
        # 'plabels': {
        #     'folders': [os.path.join(base_folder, 'plabels')],
        #     'columns': 'pid VARCHAR, label VARCHAR',
        #     'mapping': '*'
        # },
        # 'qtriples': {
        #     'folders': [os.path.join(base_folder, 'entity_rels')],
        #     'columns': 'qid_head VARCHAR, pid VARCHAR, qid_tail VARCHAR',
        #     'mapping': 'qid AS qid_head, property_id AS pid, value AS qid_tail'
        # },
        # 'vtriples': {
        #     'folders': [os.path.join(base_folder, 'entity_values')],
        #     'columns': 'qid VARCHAR, pid VARCHAR, value VARCHAR',
        #     'mapping': 'qid, property_id AS pid, value'
        # },
        # 'etriples': {
        #     'folders': [os.path.join(base_folder, 'external_ids')],
        #     'columns': 'qid VARCHAR, pid VARCHAR, mid VARCHAR',
        #     'mapping': 'qid, property_id AS pid, value AS mid'
        # }
        # 'wikilinks': {
        #     'folders': [os.path.join(base_folder, 'wikipedia_links')],
        #     'columns': 'qid VARCHAR, wiki_title VARCHAR',
        #     'mapping': 'qid, wiki_title'
        # }
        # 'descriptions': {
        #     'folders': [os.path.join(base_folder, 'descriptions')],
        #     'columns': 'qid VARCHAR, description VARCHAR',
        #     'mapping': '*'
        # }
        'wikilinks': {
            'folders': [os.path.join(base_folder, 'wikipedia')],
            'columns': 'qid VARCHAR, wiki_title VARCHAR, text VARCHAR',
            'mapping': 'qid, wiki_title, text'
        },
        'aliases': {
            'folders': [os.path.join(base_folder, 'aliases')],
            'columns': 'qid VARCHAR, alias VARCHAR',
            'mapping': '*'
        }
    }

    # -----------------------------
    # Import each configuration
    # -----------------------------
    for table_name, config in folder_configs.items():
        import_jsonl_folder(conn, config['folders'], table_name, config['columns'], config['mapping'])

    end_time = time.time()
    print(f"\nTotal import time: {end_time - start_time} seconds")
    # -----------------------------
    # Test query
    # -----------------------------
    start_time = time.time()
    sample_qid = 'Q42'  # Example qid
    result = conn.execute("SELECT * FROM qlabels WHERE qid = ?", (sample_qid,)).fetchall()
    print(f"\nSample query for qid={sample_qid}: {result}")
    end_time = time.time()
    print(f"\nTotal query time: {end_time - start_time} seconds")

    conn.close()

if __name__ == "__main__":
    main()