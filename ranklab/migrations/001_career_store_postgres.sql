-- RankLab career workspace schema for Supabase Postgres.
-- Run as the project postgres/admin role. The application role is provisioned separately.
CREATE SCHEMA IF NOT EXISTS ranklab_private AUTHORIZATION postgres;
REVOKE ALL ON SCHEMA ranklab_private FROM PUBLIC, anon, authenticated;
GRANT USAGE ON SCHEMA ranklab_private TO ranklab_app;

CREATE TABLE IF NOT EXISTS ranklab_private.career_profiles (
  user_id text PRIMARY KEY,
  profile_json text NOT NULL,
  updated_at timestamptz NOT NULL
);

CREATE TABLE IF NOT EXISTS ranklab_private.career_jobs (
  job_id text PRIMARY KEY,
  user_id text NOT NULL REFERENCES ranklab_private.career_profiles(user_id) ON DELETE CASCADE,
  title text NOT NULL,
  company text NOT NULL,
  description text NOT NULL,
  created_at timestamptz NOT NULL
);

CREATE TABLE IF NOT EXISTS ranklab_private.career_runs (
  run_id text PRIMARY KEY,
  user_id text NOT NULL REFERENCES ranklab_private.career_profiles(user_id) ON DELETE CASCADE,
  intent text NOT NULL,
  result_json text NOT NULL,
  created_at timestamptz NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_career_jobs_user
  ON ranklab_private.career_jobs(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_career_runs_user
  ON ranklab_private.career_runs(user_id, created_at DESC);

REVOKE ALL ON ALL TABLES IN SCHEMA ranklab_private FROM PUBLIC, anon, authenticated;

ALTER TABLE ranklab_private.career_profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE ranklab_private.career_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE ranklab_private.career_runs ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS ranklab_app_all ON ranklab_private.career_profiles;
DROP POLICY IF EXISTS ranklab_app_all ON ranklab_private.career_jobs;
DROP POLICY IF EXISTS ranklab_app_all ON ranklab_private.career_runs;

CREATE POLICY ranklab_app_all ON ranklab_private.career_profiles
  FOR ALL TO ranklab_app USING (true) WITH CHECK (true);
CREATE POLICY ranklab_app_all ON ranklab_private.career_jobs
  FOR ALL TO ranklab_app USING (true) WITH CHECK (true);
CREATE POLICY ranklab_app_all ON ranklab_private.career_runs
  FOR ALL TO ranklab_app USING (true) WITH CHECK (true);

GRANT SELECT, INSERT, UPDATE, DELETE
  ON ALL TABLES IN SCHEMA ranklab_private TO ranklab_app;
ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA ranklab_private
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO ranklab_app;
