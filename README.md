# Video-Streaming

Person detection defaults to at most 5 predictions per second across all viewers.
Set `INFERENCE_FPS` to a positive number before starting the app or benchmark.
For example, in PowerShell run `$env:INFERENCE_FPS = "3"` followed by
`python app.py`. Restart after changing the setting. Video capture runs independently.
