# Label version v1.2

Written by `scripts/26_label_version.py`. Copy of `data/labelling` rounds [1, 2] into `data/labelling_v1.2` (92 label files, 6260 shapes, PNGs copied). Fix list: `config/label_fixes_v1.2.csv`.

Removed 2 shapes; 2 files differ from the source, all other files are byte-identical copies.

| round | file | shape index | was | reason |
|---|---|---|---|---|
| 1 | `rec2123_seq027_f1500.json` | 52 | bee {"flying": false, "unsure": true} | wasp (David 15.11.; was bee + unsure; val) |
| 1 | `rec2123_seq033_f0900.json` | 0 | bee {"flying": true, "unsure": false} | wasp (David 15.11.; was bee + flying; test) |
