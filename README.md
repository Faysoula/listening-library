# Restoring Arabic 78s: listening gallery

Damaged Arabic 78 rpm records from the Great 78 Project, before and after restoration by Aalto's published model
and by our own models (CMPS 364, American University of Beirut).

The page is plain HTML, CSS and JavaScript with no build step:

- `index.html`, `style.css`, `app.js`: the page
- `records.js`: the list of records and their audio files
- `audio1/` to `audio4/`: 30-second MP3 excerpts, one per record and version
- `audio5/`: generative restoration pilot (Model 5 + BABE-2) for the 16 heavily damaged records, first 12 seconds only

To view it locally, open `index.html` in a browser (sound works; the spectrograms need a web address).
- `fonts/`: Fraunces and Rubik web fonts (SIL Open Font License, see the license files)

The spectrograms are drawn in the browser from the MP3s, so they only appear when the page is opened from its web
address (for example GitHub Pages), not from a file on your computer.
