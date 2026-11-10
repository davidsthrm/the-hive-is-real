# Dataset overview (thehiveisreal)

Columns: file_name, sequence_id, source_recording, sequence_index, start_time_s, duration_s, n_frames, fps, width, height, video_relpath

## Checks against the dataset card

- **OK** number of sequences: 96 (card: 96)
- **OK** sequences per recording: {2123: 75, 2125: 21} (card: {2123: 75, 2125: 21})
- **OK** frames per sequence: [1800]
- **OK** fps: [59.94]
- **OK** sequence_id unique: 96 unique

## Frame-contiguous runs (never concatenate across recordings)

|   source_recording |   first_index |   last_index |   n_sequences |   approx_minutes |
|-------------------:|--------------:|-------------:|--------------:|-----------------:|
|               2123 |            15 |           89 |            75 |             37.5 |
|               2125 |             0 |           20 |            21 |             10.5 |

## First rows

| file_name                 | sequence_id    |   source_recording |   sequence_index |   start_time_s |   duration_s |   n_frames |   fps |   width |   height | video_relpath             |
|:--------------------------|:---------------|-------------------:|-----------------:|---------------:|-------------:|-----------:|------:|--------:|---------:|:--------------------------|
| videos/rec2123_seq015.mp4 | rec2123_seq015 |               2123 |               15 |            450 |        30.03 |       1800 | 59.94 |    1080 |     1920 | videos/rec2123_seq015.mp4 |
| videos/rec2123_seq016.mp4 | rec2123_seq016 |               2123 |               16 |            480 |        30.03 |       1800 | 59.94 |    1080 |     1920 | videos/rec2123_seq016.mp4 |
| videos/rec2123_seq017.mp4 | rec2123_seq017 |               2123 |               17 |            510 |        30.03 |       1800 | 59.94 |    1080 |     1920 | videos/rec2123_seq017.mp4 |
| videos/rec2123_seq018.mp4 | rec2123_seq018 |               2123 |               18 |            540 |        30.03 |       1800 | 59.94 |    1080 |     1920 | videos/rec2123_seq018.mp4 |
| videos/rec2123_seq019.mp4 | rec2123_seq019 |               2123 |               19 |            570 |        30.03 |       1800 | 59.94 |    1080 |     1920 | videos/rec2123_seq019.mp4 |
