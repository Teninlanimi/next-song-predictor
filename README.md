# Next Song Predictor

Predicts the next song you'll play, using your own listening history. The model
looks at what you just played, what you've been playing lately, and what time it is,
then returns its top 10 guesses.

**Live demo:** https://next-song-predictor.vercel.app (demo data)

## Quick start

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python train.py --synthetic        # demo on generated data
.venv\Scripts\python predict.py                  # top 10 guesses for the next song
.venv\Scripts\python -m streamlit run app.py     # pink & purple dashboard
```

## Dashboard

`streamlit run app.py` opens a dashboard in your browser. Use the demo data, or drop your
Spotify JSON files or a CSV into the sidebar. The files are read on your own computer and never uploaded anywhere.

| Tab | What it shows |
|---|---|
| 🎶 Your listening | Plays, songs, artists and hours listened; plays per week; top artists; a day × hour heatmap of when you listen |
| 🎁 Year Rewind | Your last 12 months as story cards: minutes listened, top artists and songs, your most-repeated song in one day, your longest session, a listening personality (Night Owl, Early Bird…), and your most predictable song-to-song move |
| 🔮 Predict next song | Pick a song you just played and see the model's top 10 next guesses with confidence, next to what you actually played after it before |
| 🏆 Model scoreboard | Every model's top-1 and top-10 hit rate on your most recent sessions, plus which features the ranker leans on |
| 🌊 Song flow | A Sankey diagram of which artist you move to next |

### Static site (Vercel)

Vercel can't run Streamlit, which needs a server that stays running. So the hosted version
is a static page in `web/`, with every number computed in advance by `export_web.py`:

```powershell
.venv\Scripts\python export_web.py     # rewrites web/data.json from the demo data
```

It has the same four tabs, and the predictions cover every song in the library. It can't train
on uploaded files. `vercel.json` serves `web/` with no build step, and `.vercelignore` uploads
only that folder. Pushing to `main` redeploys the site.

> Running `export_web.py --data <your files>` puts your listening history into `web/data.json`.
> Commit that file only if you're happy for your history to be public.

## Using your own data

**Spotify (best):** go to Spotify → Account → Privacy settings → *Download your data*.
- *Account data* arrives in about 5 days and covers the last year (`StreamingHistory_music_*.json`).
- *Extended streaming history* takes up to 30 days and covers your whole account
  (`Streaming_History_Audio_*.json`). It also records **why** each track started, so
  `--choices-only` can keep just the songs you picked yourself and drop autoplay.

Unzip the export into this folder and run:

```powershell
.venv\Scripts\python train.py --data my_spotify_data
```

**Anything else** (Last.fm, Apple Music, Boomplay, Audiomack): save a CSV with the columns
`timestamp,artist,track` and pass it with `--data plays.csv`.

Then:

```powershell
.venv\Scripts\python predict.py --after "Asake - Lonely At The Top"
```

## How it works

1. **Clean:** plays under 30 seconds count as skips and are dropped, and so are podcasts.
2. **Sessions:** a gap of 30 minutes or more starts a new listening session. The task is to
   predict each song in a session from the songs before it.
3. **Time split:** older sessions are used for training and the most recent 20% for testing.
   A random split would let the model learn from songs played *after* the one it is guessing.
4. **Models:** each one is compared with simple baselines:

| Model | Idea |
|---|---|
| Most played (all time / recently) | Recommend your favourites |
| Repeat last song | You'll play it again |
| Markov chain | What usually came after the previous song? |
| **Learned ranker** | Picks about 100 candidate songs, then a gradient-boosted model scores them on 11 features (transition probability, artist-to-artist flow, how long since you played it, time-of-day fit, ...) |

**Leakage guard:** if the ranker learned from the same plays that its transition counts
came from, the "what follows what" feature would already contain the answer. So the training
period is split in two: counts come from the first 75%, and the ranker learns on the last 25%.

## Results on synthetic data

These numbers only show that the pipeline works. They say nothing about how well it predicts a real person.

| Model | hit@1 | hit@10 | hit@10, excluding repeats |
|---|---|---|---|
| Most played (all time) | 0.045 | 0.143 | 0.110 |
| Repeat last song | 0.149 | 0.234 | 0.100 |
| Markov chain | 0.135 | 0.399 | 0.334 |
| **Learned ranker** | **0.144** | **0.485** | **0.396** |

The ranker's scores can move by about a point between runs, because gradient boosting adds numbers up across several CPU threads.

`hit@10` means the song you actually played was in the model's top 10 guesses.
The "excluding repeats" column matters because playing the same song twice is easy to predict
and can make a model look better than it is. `train.py` also prints **coverage**, the share of
test plays that were songs seen in training. No model here can guess a song you've never played,
so coverage is the ceiling for every score.

## Limits / next steps

- **New songs:** it can't recommend music you've never heard, because it predicts from your history, not from a catalogue.
- **Sequence model:** a GRU or SASRec-style transformer could learn longer patterns, but it needs
  much more history than one person usually has.
- **Audio features:** adding genre, tempo or energy (for example from a public dataset) would help with songs you rarely play.

## Project layout

```
nextsong/data.py      load Spotify JSON / CSV, clean, sessionize, time split
nextsong/synth.py     synthetic listening history generator
nextsong/models.py    baselines, Markov chain, candidate generation + GBM ranker
nextsong/evaluate.py  hit@k, MRR, repeat / coverage slices
nextsong/pipeline.py  clean -> split -> train -> evaluate -> refit, shared by CLI and app
nextsong/wrapped.py   Year Rewind stats (top artists/songs, on repeat, personality, ...)
app.py                Streamlit dashboard (theme in .streamlit/config.toml)
export_web.py         bake results into web/data.json for the static site
web/                  static pink & purple dashboard deployed to Vercel
train.py              train, evaluate, save model.pkl
predict.py            top-k next-song guesses
tests/                loader, leakage and model tests
```
