-- =====================================================================
-- EXAMPLE ONLY. datavyn never runs this file. A database administrator
-- runs it once, by hand, after replacing every placeholder below.
--
-- Why this matters: datavyn's column exclusion (DATA_AGENT_EXCLUDED_COLUMNS)
-- is a convenience that keeps names out of the prompt and redacts values.
-- It is NOT a security boundary. A generated query can still be written
-- against a column it was not told about, and whole-row references
-- (SELECT u FROM users u) are not detected by name. The database role is the
-- boundary. Grant the role only the columns it may read.
--
-- Run ONE option, not both: option B's REVOKE removes option A's grants.
-- Placeholders: your_database_name, datavyn_readonly, CHANGE_ME_STRONG_PASSWORD,
-- and the table and column names (users, id, city, created_at, email, phone).
-- =====================================================================

-- Option A (recommended): column-level grants on the base tables.
-- The role sees only these columns in information_schema, so the prompt
-- cannot describe the others, and PostgreSQL refuses any query that touches them.

CREATE ROLE datavyn_readonly LOGIN PASSWORD 'CHANGE_ME_STRONG_PASSWORD'
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION;

GRANT CONNECT ON DATABASE your_database_name TO datavyn_readonly;
GRANT USAGE ON SCHEMA public TO datavyn_readonly;

-- Remove the broad grant that sql/readonly_role.sql gives, if it was applied:
REVOKE SELECT ON ALL TABLES IN SCHEMA public FROM datavyn_readonly;

-- Grant only the columns the application may read:
GRANT SELECT (id, city, created_at) ON public.users TO datavyn_readonly;

-- Session defaults, as in sql/readonly_role.sql:
ALTER ROLE datavyn_readonly SET default_transaction_read_only = on;
ALTER ROLE datavyn_readonly SET statement_timeout = '15s';

-- Option B (alternative): a view that omits sensitive columns, with no grant
-- on the base table. The view must be in schema public, because datavyn
-- describes only that schema.

CREATE VIEW public.users_safe AS
    SELECT id, city, created_at FROM public.users;

REVOKE ALL ON public.users FROM datavyn_readonly;
GRANT SELECT ON public.users_safe TO datavyn_readonly;

-- Verification, run as datavyn_readonly. Each statement should FAIL:
--   SELECT email FROM public.users;       -- permission denied for column email
--   SELECT * FROM public.users;           -- fails: role lacks SELECT on email and phone
-- And this should succeed:
--   SELECT id, city FROM public.users LIMIT 5;
