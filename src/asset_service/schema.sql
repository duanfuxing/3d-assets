CREATE TABLE IF NOT EXISTS assets(
 id text PRIMARY KEY, tenant text NOT NULL, name text NOT NULL,
 original text NOT NULL, digest text NOT NULL, preferred text,
 created timestamptz NOT NULL DEFAULT now(), deleted timestamptz, purged timestamptz
);
CREATE INDEX IF NOT EXISTS assets_owner ON assets(tenant,created DESC);
CREATE TABLE IF NOT EXISTS tasks(
 id text PRIMARY KEY, tenant text NOT NULL, asset text NOT NULL REFERENCES assets(id),
 config jsonb NOT NULL, signature text NOT NULL, mode text NOT NULL CONSTRAINT tasks_geometry_mode CHECK(mode IN ('quick','fine','hd')),
 parent text, state text NOT NULL DEFAULT 'queued', generation int NOT NULL DEFAULT 0, failures int NOT NULL DEFAULT 0,
 node text, lease text, expires timestamptz, upstream text, error text, result jsonb,
 created timestamptz NOT NULL DEFAULT now(), started timestamptz, finished timestamptz,
 due timestamptz NOT NULL DEFAULT now(), announced timestamptz, changed timestamptz NOT NULL DEFAULT now()
);
-- The original inline check was named tasks_mode_check by PostgreSQL.
DO $geometry$
BEGIN
 IF EXISTS(SELECT 1 FROM pg_constraint WHERE conrelid='tasks'::regclass AND conname='tasks_mode_check') THEN
   ALTER TABLE tasks DROP CONSTRAINT tasks_mode_check;
   ALTER TABLE tasks ADD CONSTRAINT tasks_geometry_mode CHECK(mode IN ('quick','fine','hd'));
 END IF;
END $geometry$;
CREATE INDEX IF NOT EXISTS pending_by_mode ON tasks(mode,state,due,created);
CREATE INDEX IF NOT EXISTS dedup ON tasks(tenant,signature);
CREATE TABLE IF NOT EXISTS requests(
 tenant text, idempotency text, signature text NOT NULL, task text NOT NULL REFERENCES tasks(id),
 PRIMARY KEY(tenant,idempotency)
);
CREATE TABLE IF NOT EXISTS attempts(
 id text PRIMARY KEY, task text NOT NULL REFERENCES tasks(id), generation int NOT NULL,
 node text NOT NULL, started timestamptz DEFAULT now(), finished timestamptz, status text,
 UNIQUE(task,generation)
);
CREATE TABLE IF NOT EXISTS task_events(
 id bigserial PRIMARY KEY, task text REFERENCES tasks(id), at timestamptz DEFAULT now(), state text, code text
);
CREATE TABLE IF NOT EXISTS workers(id text PRIMARY KEY, seen timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS versions(
 id text PRIMARY KEY, task text NOT NULL UNIQUE REFERENCES tasks(id), asset text NOT NULL REFERENCES assets(id),
 mode text NOT NULL, manifest jsonb NOT NULL, created timestamptz DEFAULT now()
);
CREATE TABLE IF NOT EXISTS outbox(
 task text PRIMARY KEY REFERENCES tasks(id), sent_at timestamptz
);
CREATE TABLE IF NOT EXISTS objects(
 key text PRIMARY KEY, asset text NOT NULL, attempt text, created timestamptz DEFAULT now(),
 gc_after timestamptz, removed timestamptz
);

ALTER TABLE tasks ADD COLUMN IF NOT EXISTS reuse_count bigint NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS ready_for_cleanup ON objects(gc_after) WHERE removed IS NULL;
CREATE INDEX IF NOT EXISTS events_by_task ON task_events(task,id);
CREATE INDEX IF NOT EXISTS versions_by_asset ON versions(asset,created DESC);


ALTER TABLE assets ADD COLUMN IF NOT EXISTS tags text[] NOT NULL DEFAULT '{}';
ALTER TABLE workers ADD COLUMN IF NOT EXISTS telemetry jsonb NOT NULL DEFAULT '{}';
ALTER TABLE workers ADD COLUMN IF NOT EXISTS paused boolean NOT NULL DEFAULT false;
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS upstream_node text;
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS submitting boolean NOT NULL DEFAULT false;
CREATE INDEX IF NOT EXISTS tenant_created ON tasks(tenant,created DESC);
CREATE TABLE IF NOT EXISTS deliveries(
 id text PRIMARY KEY,tenant text NOT NULL,task text NOT NULL UNIQUE REFERENCES tasks(id),
 payload jsonb NOT NULL,due timestamptz DEFAULT now(),attempts int DEFAULT 0,
 delivered timestamptz,error text,claimed text);
CREATE INDEX IF NOT EXISTS hook_due ON deliveries(due) WHERE delivered IS NULL;
CREATE TABLE IF NOT EXISTS audit_events(
 id bigserial PRIMARY KEY, at timestamptz DEFAULT now(),owner text,action text,target text);
CREATE TABLE IF NOT EXISTS admissions(
 tenant text PRIMARY KEY, minute timestamptz NOT NULL, requests integer NOT NULL);
CREATE TABLE IF NOT EXISTS dispatch(
 tenant text,mode text,last_run timestamptz NOT NULL,PRIMARY KEY(tenant,mode));

CREATE TABLE IF NOT EXISTS asset_search(
 version text PRIMARY KEY REFERENCES versions(id) ON DELETE CASCADE,
 encoder text NOT NULL, embedding real[] NOT NULL CHECK(cardinality(embedding)=512)
);

CREATE TABLE IF NOT EXISTS asset_tagging(
 version text PRIMARY KEY REFERENCES versions(id) ON DELETE CASCADE,
 state text NOT NULL DEFAULT 'queued' CHECK(state IN ('queued','running','completed','failed')),
 attempts integer NOT NULL DEFAULT 0, due timestamptz NOT NULL DEFAULT now(),
 lease text, expires timestamptz, error text, model text,
 labels jsonb, keywords text[] NOT NULL DEFAULT '{}',
 updated timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS asset_tagging_pending ON asset_tagging(due) WHERE state='queued';
CREATE INDEX IF NOT EXISTS asset_tagging_leases ON asset_tagging(expires) WHERE state='running';

ALTER TABLE assets ADD COLUMN IF NOT EXISTS description text NOT NULL DEFAULT '';
ALTER TABLE assets ADD COLUMN IF NOT EXISTS fingerprint bytea;
CREATE TABLE IF NOT EXISTS discovery_daily(
 day date NOT NULL DEFAULT CURRENT_DATE, tenant text NOT NULL, channel text NOT NULL,
 outcome text NOT NULL, hits bigint NOT NULL DEFAULT 1,
 PRIMARY KEY(day,tenant,channel,outcome)
);
ALTER TABLE asset_tagging ADD COLUMN IF NOT EXISTS reference_used boolean NOT NULL DEFAULT false;
CREATE TABLE IF NOT EXISTS tagger_status(
 id text PRIMARY KEY, seen timestamptz NOT NULL DEFAULT now(), telemetry jsonb NOT NULL
);
