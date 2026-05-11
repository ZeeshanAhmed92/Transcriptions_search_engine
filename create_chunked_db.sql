PRAGMA foreign_keys = ON;

ATTACH DATABASE 'transcriptions.db' AS src;

CREATE TABLE IF NOT EXISTS jobs (
    job_id          TEXT PRIMARY KEY,
    status          TEXT NOT NULL DEFAULT 'queued',
    language        TEXT,
    total_files     INTEGER DEFAULT 0,
    completed_files INTEGER DEFAULT 0,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transcription_chunks (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    source_transcription_id INTEGER NOT NULL,
    job_id                  TEXT NOT NULL,
    channel                 TEXT NOT NULL,
    filename                TEXT NOT NULL,
    date                    TEXT NOT NULL,
    recorded_at             TEXT,
    chunk_index             INTEGER NOT NULL,
    start_time_sec          REAL NOT NULL,
    end_time_sec            REAL NOT NULL,
    chunk_text              TEXT NOT NULL,
    file_status             TEXT NOT NULL DEFAULT 'success',
    error_msg               TEXT,
    saved_at                TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id),
    UNIQUE (source_transcription_id, chunk_index)
);

DELETE FROM jobs;
INSERT INTO jobs (
    job_id,
    status,
    language,
    total_files,
    completed_files,
    created_at
)
SELECT
    job_id,
    status,
    language,
    total_files,
    completed_files,
    created_at
FROM src.jobs;

DELETE FROM transcription_chunks;
INSERT INTO transcription_chunks (
    source_transcription_id,
    job_id,
    channel,
    filename,
    date,
    recorded_at,
    chunk_index,
    start_time_sec,
    end_time_sec,
    chunk_text,
    file_status,
    error_msg,
    saved_at
)
SELECT
    t.id AS source_transcription_id,
    t.job_id,
    t.channel,
    t.filename,
    t.date,
    t.recorded_at,
    CAST(j.key AS INTEGER) AS chunk_index,
    CAST(json_extract(j.value, '$.start') AS REAL) AS start_time_sec,
    CAST(json_extract(j.value, '$.end') AS REAL) AS end_time_sec,
    trim(COALESCE(json_extract(j.value, '$.text'), '')) AS chunk_text,
    t.file_status,
    t.error_msg,
    t.saved_at
FROM src.transcriptions t
JOIN json_each(t.content) j
WHERE json_valid(t.content) = 1
  AND json_type(t.content) = 'array'
  AND json_type(j.value) = 'object'
  AND json_extract(j.value, '$.start') IS NOT NULL
  AND json_extract(j.value, '$.end') IS NOT NULL
  AND trim(COALESCE(json_extract(j.value, '$.text'), '')) <> '';

CREATE INDEX IF NOT EXISTS idx_tc_job ON transcription_chunks(job_id);
CREATE INDEX IF NOT EXISTS idx_tc_channel ON transcription_chunks(channel);
CREATE INDEX IF NOT EXISTS idx_tc_file ON transcription_chunks(filename);
CREATE INDEX IF NOT EXISTS idx_tc_date ON transcription_chunks(date);
CREATE INDEX IF NOT EXISTS idx_tc_start_end ON transcription_chunks(start_time_sec, end_time_sec);
CREATE INDEX IF NOT EXISTS idx_tc_job_channel_file ON transcription_chunks(job_id, channel, filename);

DETACH DATABASE src;
