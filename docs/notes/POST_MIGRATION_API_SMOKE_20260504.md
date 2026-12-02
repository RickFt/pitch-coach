Post-migration API smoke checks (2026-05-04)

Prerequisites
- Run SQL from docs/SUPABASE_MIGRATION_20260504.md first.
- App deployed and reachable at https://project-x-dashboard.fly.dev.

Suggested quick path
1) Login as admin.
2) Create institution.
3) Create cohort.
4) Generate cohort code.
5) Register learner with cohort_code.
6) Create instructor.
7) Open instructor page and verify session list and review endpoints.

PowerShell examples

$Base = "https://project-x-dashboard.fly.dev"
$Session = New-Object Microsoft.PowerShell.Commands.WebRequestSession

# 1) Admin login
$loginBody = @{ email = "admin@projectx.local"; password = "<ADMIN_PASSWORD>" } | ConvertTo-Json
Invoke-WebRequest -Uri "$Base/api/auth/login" -Method Post -WebSession $Session -ContentType "application/json" -Body $loginBody

# 2) Create institution
$instBody = @{ name = "HEC Demo"; slug = "hec-demo"; contact_email = "ops@hec-demo.fr"; plan = "enterprise" } | ConvertTo-Json
$inst = Invoke-RestMethod -Uri "$Base/api/admin/institutions" -Method Post -WebSession $Session -ContentType "application/json" -Body $instBody
$instId = $inst.institution.id

# 3) Create cohort
$cohortBody = @{ institution_id = $instId; name = "Promo 2026"; jury_target = "hec" } | ConvertTo-Json
$cohort = Invoke-RestMethod -Uri "$Base/api/admin/cohorts" -Method Post -WebSession $Session -ContentType "application/json" -Body $cohortBody
$cohortId = $cohort.cohort.id

# 4) Generate cohort code
$codeRes = Invoke-RestMethod -Uri "$Base/api/admin/cohorts/$cohortId/generate-code" -Method Patch -WebSession $Session
$cohortCode = $codeRes.cohort_code
$cohortCode

# 5) Create instructor
$instrBody = @{ email = "coach.hec.demo@example.com"; full_name = "Coach HEC Demo"; institution_id = $instId } | ConvertTo-Json
$instr = Invoke-RestMethod -Uri "$Base/api/admin/instructors" -Method Post -WebSession $Session -ContentType "application/json" -Body $instrBody
$instr

# 6) Optional: list cohorts/users (admin)
Invoke-RestMethod -Uri "$Base/api/admin/cohorts" -Method Get -WebSession $Session
Invoke-RestMethod -Uri "$Base/api/admin/users" -Method Get -WebSession $Session

Learner registration test
- Open /register in browser and use:
  - invite_code: valid active invite
  - cohort_code: value from step 4
- After register, call /api/auth/me and verify:
  - user.cohort_id not null
  - user.institution_id not null
  - user.cohort_name set
  - user.institution_name set
  - user.jury_target set

Instructor UI checks
- Login with the instructor account from step 5.
- Open /instructor.
- Verify:
  - Cohort filter loads at least one cohort.
  - Sessions list renders for finalized learner sessions.
  - Opening a session shows summary/transcript tabs.
  - Saving a review updates badge from pending to reviewed.

Learner history feedback checks
- Login as learner and open dashboard history.
- For live sessions, click "Feedback instructeur".
- Verify review content is returned from /api/coach/sessions/<session_id>/review.

Expected success criteria
- No 500 on institution/admin/instructor endpoints.
- cohort_code generated and persisted.
- learner registration binds to cohort via cohort_code.
- instructor review CRUD works and is visible to learner.
