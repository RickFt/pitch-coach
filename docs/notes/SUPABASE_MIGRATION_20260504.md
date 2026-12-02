Supabase migration runbook (2026-05-04)

Goal
- Activate the institution + cohort_code + instructor review schema used by the dashboard.

Where to run
- Supabase Dashboard
- SQL Editor

Step 1: execute migration

CREATE TABLE IF NOT EXISTS public.institutions (
    id          UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    name        TEXT NOT NULL,
    slug        TEXT UNIQUE NOT NULL,
    contact_email TEXT,
    plan        TEXT DEFAULT 'standard',
    created_at  TIMESTAMPTZ DEFAULT timezone('utc', now())
);

CREATE TABLE IF NOT EXISTS public.cohorts (
    id              UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    institution_id  UUID NOT NULL REFERENCES public.institutions(id) ON DELETE CASCADE,
    name            TEXT NOT NULL,
    jury_target     TEXT DEFAULT 'investor',
    start_date      DATE,
    end_date        DATE,
    score_threshold REAL DEFAULT 70,
    weekly_focus    TEXT,
    created_at      TIMESTAMPTZ DEFAULT timezone('utc', now())
);
CREATE INDEX IF NOT EXISTS idx_cohorts_institution ON public.cohorts(institution_id);

ALTER TABLE public.users ADD COLUMN IF NOT EXISTS institution_id UUID REFERENCES public.institutions(id) ON DELETE SET NULL;
ALTER TABLE public.users ADD COLUMN IF NOT EXISTS cohort_id UUID REFERENCES public.cohorts(id) ON DELETE SET NULL;

ALTER TABLE public.coach_sessions ADD COLUMN IF NOT EXISTS jury_target TEXT;
ALTER TABLE public.coach_sessions ADD COLUMN IF NOT EXISTS final_score REAL;

CREATE TABLE IF NOT EXISTS public.cohort_badges (
    id          UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    user_id     UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    cohort_id   UUID NOT NULL REFERENCES public.cohorts(id) ON DELETE CASCADE,
    score       REAL NOT NULL,
    awarded_at  TIMESTAMPTZ DEFAULT timezone('utc', now()),
    UNIQUE (user_id, cohort_id)
);
CREATE INDEX IF NOT EXISTS idx_badges_cohort ON public.cohort_badges(cohort_id);

ALTER TABLE public.cohorts ADD COLUMN IF NOT EXISTS cohort_code TEXT UNIQUE;
CREATE INDEX IF NOT EXISTS idx_cohorts_code ON public.cohorts(cohort_code);

CREATE TABLE IF NOT EXISTS public.session_reviews (
    id              UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES public.coach_sessions(session_id) ON DELETE CASCADE,
    reviewer_id     UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    rating          INTEGER CHECK (rating BETWEEN 1 AND 5),
    feedback_text   TEXT,
    strengths       TEXT,
    improvements    TEXT,
    timestamp_notes JSONB DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ DEFAULT timezone('utc', now()),
    updated_at      TIMESTAMPTZ DEFAULT timezone('utc', now()),
    UNIQUE (session_id, reviewer_id)
);
CREATE INDEX IF NOT EXISTS idx_reviews_session  ON public.session_reviews(session_id);
CREATE INDEX IF NOT EXISTS idx_reviews_reviewer ON public.session_reviews(reviewer_id);

Step 2: verify migration

SELECT column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'public' AND table_name = 'cohorts' AND column_name = 'cohort_code';

SELECT column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'public' AND table_name = 'coach_sessions' AND column_name IN ('jury_target', 'final_score')
ORDER BY column_name;

SELECT table_name
FROM information_schema.tables
WHERE table_schema = 'public' AND table_name IN ('institutions', 'cohorts', 'cohort_badges', 'session_reviews')
ORDER BY table_name;

SELECT indexname
FROM pg_indexes
WHERE schemaname = 'public' AND indexname IN ('idx_cohorts_institution', 'idx_cohorts_code', 'idx_badges_cohort', 'idx_reviews_session', 'idx_reviews_reviewer')
ORDER BY indexname;

Step 3: quick smoke data checks

SELECT COUNT(*) AS cohorts_with_code
FROM public.cohorts
WHERE cohort_code IS NOT NULL;

SELECT COUNT(*) AS finalized_with_scores
FROM public.coach_sessions
WHERE status = 'finalized' AND final_score IS NOT NULL;

SELECT COUNT(*) AS total_reviews
FROM public.session_reviews;

Notes
- This migration is idempotent and can be rerun safely.
- If SQL Editor reports parser warnings that mention SQL Server syntax, ignore them and run in Supabase PostgreSQL SQL Editor only.
