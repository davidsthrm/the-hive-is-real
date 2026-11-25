# HexImage

A bee close-up cut as a comb (hexagon, pointy top); up to three form a small comb.

**When:** when a station needs an example a sentence cannot show: a passing and a lingering bee, a cluster at the entrance, a detector mask. At most three per slide, not on every slide.

**You provide:** square crops from frames or renderer videos (insert locally, never upload), one word as a label next to or below each in `label`, colours inside the image as in the renderer (`sage` passing, `violet` lingering). In Python: `style.hex_crop(img, ground=None)` gives a transparent-cornered PNG.

**Rules**
- Width via `--hex-w` (default 240 px = 4.23 cm); the height follows the hexagon.
- Three combs stand as a cluster (`.ts-combcluster`): two above, one offset below, 8 px gap.
- No frame, no shadow, no number or icon inside the comb.
- PowerPoint: insert picture, "Crop to Shape", hexagon rotated 90°.
