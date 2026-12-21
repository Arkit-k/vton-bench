# Benchmark fixtures — attribution and provenance

## Ethnic-wear fixtures (spec §11)

Sourced from Wikimedia Commons for the knee-length-kurta check. All are
full-body, knee-length kurta/kurti on a person — which is the case spec §11
predicts CatVTON renders as a torso-length top or a dress over bare legs.

| File | Licence | Author | Source |
|---|---|---|---|
| `person_women_kurti_green.jpg` | CC BY-SA 4.0 | Govindliya | [Commons](https://commons.wikimedia.org/wiki/File:Ladies_kurta_green.jpg) |
| `person_women_kurti_white.jpg` | CC BY-SA 4.0 | Govindliya | [Commons](https://commons.wikimedia.org/wiki/File:Ladies_kurta_white.jpg) |
| `person_women_kurti.jpg` | CC BY-SA 4.0 | NabeelJV | [Commons](https://commons.wikimedia.org/wiki/File:Indian_woman_wearing_a_kurti.jpg) |
| `person_men_dhoti_kurta.jpg` | CC BY-SA 3.0 | Dsvyas | [Commons](https://commons.wikimedia.org/wiki/File:Man_in_Dhoti_Kurta.JPG) |
| `person_men_kurta_cream.jpg` | Public domain | Fowler&amp;fowler at English Wikiped | [Commons](https://commons.wikimedia.org/wiki/File:Kurta_traditional_front_sandalwood_buttons.jpg) |
| `person_men_kurta_gold.jpg` | Public domain | Fowler&amp;fowler at English Wikiped | [Commons](https://commons.wikimedia.org/wiki/File:Silk_kurta_churidar_mojari2.jpg) |

## Owner-supplied fixture

`garment_flatlay_embroidered_top_user.jpg` (736x1308) — photographed by the
project owner. **Not a clean garment reference, deliberately kept as the
hard-case segmentation fixture**: it is exactly the kind of photo this app's
users will take. Two garments in frame (jeans + embroidered top), a perfume
bottle and lip gloss resting *on* the fabric, the top folded rather than laid
open, and cropped at the right and bottom edges. If `rembg` produces a usable
cutout from this, the preprocessing stage handles real input.

## Primary ethnic-wear garment (owner-supplied)

`garment_kurta_cream_gold_user.jpg` (720x1280) and its tighter crop
`garment_kurta_cream_gold_user_crop.jpg` — a cream-and-gold embroidered kurta
photographed by the project owner. **This is the §11 reference garment.** The
whole garment is in frame: collar, button placket, both sleeves, body, and the
gold-bordered hem, and it is knee-length, which is precisely the case the
LiveMirror paper predicts CatVTON renders as a torso-length top or a dress over
bare legs.

Known imperfections, left in deliberately: shot at an angle rather than straight
overhead (mild perspective), cluttered background (bed, floor tiles, rug), a
second garment at the right edge, and the fabric drapes rather than lying
perfectly flat. The crop removes most of the right-edge intrusion. Segmentation
is expected to cope with all of this — that is what the preprocessing stage is
for — and the imperfections make it a more honest test than a studio shot.

## Previously known gap: flat-lay kurta garment shot — NOW CLOSED

Wikimedia Commons has **no isolated kurta product image** — every result is
on-model. Try-on models want a garment on a plain background, so the ethnic-wear
check currently has good *person* inputs and no ideal *garment* input.

Closed by the owner-supplied kurta above. Segmenting a garment out of an
on-model Commons shot with `rembg` remains available as a fallback comparison,
but is no longer necessary for the §11 baseline.

## CatVTON demo fixtures

`person_men_yifeng.png`, `person_women_049713.jpg`, `garment_upper_21514384.jpg`
and `garment_overall_21744571.jpg` are the project's own demo images from its
HuggingFace Space, used for the baseline (non-ethnic-wear) measurements. Not
Commons-licensed; retained for benchmark comparability only.
