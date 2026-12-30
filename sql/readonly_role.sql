-- =====================================================================
-- Read-only database role for the datavyn application.
--
-- Run ONCE, manually, as a privileged administrator (NOT from the app).
-- Before running:
--   1. Replace CHANGE_ME_STRONG_PASSWORD with a long random password.
--   2. Replace your_database_name with the database from your .env file.
-- Then set user/password in .env to datavyn_readonly and the password above.
--
-- This is the primary SQL security control. Even if a malicious query gets
-- past the application-level validator, the database refuses writes.
--
-- This role grants SELECT on every table, so it does NOT limit which columns
-- can be read. To keep sensitive columns out of reach, use column-level grants
-- or views instead. See sql/restricted_access_example.sql.
-- =====================================================================

CREATE ROLE datavyn_readonly
    LOGIN
    PASSWORD 'CHANGE_ME_STRONG_PASSWORD'
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION;

-- Connection and read-only access to the public schema only
GRANT CONNECT ON DATABASE your_database_name TO datavyn_readonly;
GRANT USAGE ON SCHEMA public TO datavyn_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO datavyn_readonly;

-- Apply the same SELECT-only rule to tables created later by the loader
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO datavyn_readonly;

-- Session defaults: every transaction is read-only and bounded in time
ALTER ROLE datavyn_readonly SET default_transaction_read_only = on;
ALTER ROLE datavyn_readonly SET statement_timeout = '15s';
ALTER ROLE datavyn_readonly SET idle_in_transaction_session_timeout = '15s';

-- Prevent creating objects in the public schema (PostgreSQL < 15 grants this to PUBLIC by default)
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE CREATE ON SCHEMA public FROM datavyn_readonly;

-- Verification (run as the role after setup; both statements should FAIL):
--   DELETE FROM public.users;            -- expected: permission denied / read-only transaction
--   CREATE TABLE public.should_fail(x int);  -- expected: permission denied / read-only transaction
-- And this should succeed:
--   SELECT COUNT(*) FROM public.users;
