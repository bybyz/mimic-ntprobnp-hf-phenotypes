-- DuckDB template after secure staging of source CSV.GZ files.
SELECT table_schema, table_name, estimated_size, column_count
FROM duckdb_tables() ORDER BY 1,2;
