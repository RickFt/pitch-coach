# Metadata schema (`*.sample.json`)

Each sample needs one JSON metadata file.

```json
{
  "sample_id": "inv_0001",
  "speaker_id": "spk_001",
  "vertical": "investor_pitch",
  "audio_path": "data/raw/investor_pitch/spk_001/inv_0001/audio.wav",
  "video_path": "data/raw/investor_pitch/spk_001/inv_0001/video.mp4",
  "audio_cloud_uri": "s3://projectx-samples/raw/investor_pitch/spk_001/inv_0001/audio.wav",
  "video_cloud_uri": "s3://projectx-samples/raw/investor_pitch/spk_001/inv_0001/video.mp4",
  "general_scores": [72.0, 68.0, 75.0, 70.0],
  "general_tags": [0, 1, 1, 0],
  "vertical_score": 74.0,
  "vertical_tags": [0, 1, 1]
}
```

## Constraints
- `vertical` in: `investor_pitch`, `job_interview`, `student_oral`, `recrutement`, `sales_training`, `presentation`
- `general_scores`: 4 floats
- `general_tags`: 4 binary values (0/1)
- `vertical_tags`: 3 binary values (0/1)
- `speaker_id` required for anti-leak split
- `audio_cloud_uri` and `video_cloud_uri` are optional `s3://` URIs (used when local files are not present)
