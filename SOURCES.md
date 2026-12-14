# Sources

## ISL sign dictionary (ISLRTC)

- **What:** the Indian Sign Language dictionary of the Indian Sign Language Research and Training Centre (ISLRTC), Department of Empowerment of Persons with Disabilities, Government of India.
- **Where we read it:** the public Google Drive folder that ISLRTC links from its home page as "Dictionary on Google Drive" ([islrtc.nic.in](https://islrtc.nic.in/)). The same dictionary is listed on the Open Government Data platform as [Indian Sign Language Dictionary](https://www.data.gov.in/catalog/indian-sign-language-dictionary) (resource "Indian Sign Language Dictionary till January 2024").
- **What this repo holds:** only the folder listing: folder name, file name and Drive file ID, in `data/islrtc_drive_files.csv` (15,463 files, read on 2026-12-10 with `scripts/fetch_islrtc_list.py`). 13,987 are English-named videos, giving 12,385 distinct headwords; the rest are Hindi-named copies. **No video is copied into this repo or the dataset.**
- **How the demo shows signs:** it streams each video from ISLRTC's own Drive folder, so every play comes from ISLRTC's source.
- **Licence:** the data.gov.in resource page states that its content is "licensed under the Government Open Data License – India" (GODL), which allows use and adaptation with attribution (checked by Jannet on 2026-12-14). ISLRTC's website copyright policy asks that its website content not be reproduced without permission and that the source be acknowledged; we reproduce no videos and credit ISLRTC on every screen that plays a sign.
- **Attribution:** "Signs: ISLRTC Indian Sign Language Dictionary, Government of India."

## Reviewed synonym list

`data/aliases.csv` maps everyday words to dictionary videos whose file name lists synonyms (for example `I_Me.mp4`, `No_Not.mp4`, `House_Home.mp4`). Each row was checked by hand. Automatic splitting of file names was tried and rejected because it gave wrong signs ("not" matched "Average Not Worthy of Praise").

## ISLRTC YouTube channel

- **Where:** ISLRTC's official channel, linked from its home page as "Dictionary on Youtube". `scripts/fetch_islrtc_youtube.py` reads the title and video ID of every video (12,776 on 2026-12-14) into `data/islrtc_youtube_videos.csv`. No video is downloaded.
- **Why it's used first:** its titles list synonyms with commas ("near, nearby, close by"), it has everyday signs the Drive folder lacks ("money"), and YouTube's embedded player can slow a sign down. The demo plays each sign in YouTube's own player, so every view counts on ISLRTC's channel.

## Test set: ISLVT human gloss

`data/test/islvt.csv` (78 sentences) comes from the Indian Sign Language Video and Text dataset for sentences (ISLVT), Mendeley Data, [doi:10.17632/98mzk82wbb.1](https://doi.org/10.17632/98mzk82wbb.1), licensed CC BY 4.0. The original sheet is `data/test/islvt_marathi_english_isl_gloss.xlsx`. These sentences are used only for testing: `scripts/build_training_set.py` drops any training row whose sentence appears here.
