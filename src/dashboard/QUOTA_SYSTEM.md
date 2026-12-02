# Video Generation Quota System

## Overview

The quota system limits GPU costs by enforcing per-user daily limits on video generation. This prevents runaway costs during beta testing when the feature doesn't generate revenue.

## Configuration

**Default limits (per user per day):**
- Max videos: **10**
- Max total seconds: **300 seconds** (5 min)
- Max daily budget: **$50** (5000 cents)

### Cost Model

Estimated cost: **$0.30 per minute** of video generated.
- = 30 cents per 60 seconds
- = 0.5 cents per second

Example:
- 60 second video = ~30 cents
- 5-minute daily limit = ~$1.50/user/day

## API Endpoints

### 1. Get User Quota Status

```
GET /api/video/quota
```

**Response (200 OK):**
```json
{
  "today": {
    "user_id": "user123",
    "date": "2026-05-14",
    "video_count": 2,
    "total_seconds": 90,
    "total_cost_cents": 45
  },
  "limits": {
    "max_videos_per_day": 10,
    "max_seconds_per_day": 300,
    "max_cost_cents_per_day": 5000
  },
  "remaining": {
    "videos": 8,
    "seconds": 210,
    "cost_cents": 4955
  }
}
```

### 2. Generate Video (with Quota Check)

```
POST /api/video/generate
```

**Request:**
```json
{
  "character_id": "char_001",
  "script": "Hello, how are you today?",
  "duration_seconds": 30,
  "language": "en"
}
```

**Response (201 Created) - Success:**
```json
{
  "generation_id": "gen_abc123...",
  "user_id": "user123",
  "script": "Hello, how are you today?",
  "duration_seconds": 30,
  "estimated_cost_cents": 15,
  "status": "pending",
  "message": "Video generation started. Check status with generation_id.",
  "created_at": 1715702400
}
```

**Response (402 Payment Required) - Quota Exceeded:**
```json
{
  "error": "quota_exceeded",
  "message": "Daily video limit (10) reached"
}
```

Possible error messages:
- "Daily video limit (10) reached"
- "Daily duration limit (300s) reached"
- "Daily budget limit ($50.00) reached"

### 3. Get User's Generation History

```
GET /api/video/history?limit=50
```

**Response (200 OK):**
```json
{
  "user_id": "user123",
  "total_count": 15,
  "generations": [
    {
      "id": "gen_xyz789...",
      "user_id": "user123",
      "timestamp": 1715702400,
      "video_duration": 30,
      "estimated_cost_cents": 15,
      "status": "pending",
      "error_msg": null
    },
    {
      "id": "gen_uvw456...",
      "user_id": "user123",
      "timestamp": 1715702350,
      "video_duration": 60,
      "estimated_cost_cents": 30,
      "status": "completed",
      "error_msg": null
    }
  ]
}
```

### 4. Admin: Get Aggregate Stats

```
GET /api/admin/quota-stats
```

**Response (200 OK):**
```json
{
  "today": {
    "active_users": 5,
    "total_cost_cents": 2350,
    "total_cost_dollars": 23.50
  },
  "total": {
    "generations_all_time": 142
  },
  "warnings": [
    "Cost tracking is based on estimation; actual costs may vary.",
    "Budget cap: $50/user/day to prevent runaway costs."
  ],
  "generated_at": 1715702400
}
```

## Database

Quotas are persisted in SQLite at: `data/quotas.db`

### Tables

**user_quotas:**
- `user_id` (TEXT) - User identifier
- `date` (TEXT) - Date in YYYY-MM-DD format
- `video_count` (INTEGER) - Videos generated today
- `total_seconds` (INTEGER) - Total duration today
- `total_cost_cents` (INTEGER) - Estimated cost today

**generation_logs:**
- `id` (TEXT) - Unique generation ID
- `user_id` (TEXT) - User who requested
- `timestamp` (INTEGER) - Unix timestamp
- `video_duration` (INTEGER) - Duration in seconds
- `estimated_cost_cents` (INTEGER) - Estimated cost
- `status` (TEXT) - pending | completed | failed
- `error_msg` (TEXT) - Error details if failed

## Implementation Notes

1. **Thread-safe:** All quota operations use `threading.RLock()` for thread-safe SQLite access
2. **Cost estimation:** The cost model is a rough estimate. Actual costs depend on:
   - GPU instance type (RTX vs A100, etc.)
   - Inference time per second
   - Cloud provider pricing
3. **Duration cap:** Maximum video duration is hard-capped at 60 seconds per request
4. **Rate limiting:** Endpoints have per-minute limits:
   - GET `/api/video/quota`: 10 req/min
   - POST `/api/video/generate`: 5 req/min
   - GET `/api/video/history`: 10 req/min
   - GET `/api/admin/quota-stats`: 5 req/min

## Beta Testing Strategy

1. **Phase 1:** Invite-only (5-10 users), monitor daily spend
2. **Phase 2:** Watch for quota abuse patterns, adjust limits if needed
3. **Phase 3:** Add user-friendly messaging when quota is near/exceeded
4. **Phase 4:** Consider tier-based quotas (free tier, paid tier) if scaling

## Future Enhancements

- [ ] Tier-based quotas (free: 2 videos/day, pro: unlimited)
- [ ] Cost prediction API ("How much will this 45-second video cost?")
- [ ] Quota rollover (unused quota carries over to next day)
- [ ] Bulk generation with batch discounts
- [ ] Cost dashboard for users to track spending
- [ ] Admin alerts when daily spend exceeds threshold
