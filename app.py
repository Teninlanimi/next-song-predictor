"""Pink & purple dashboard for the next-song predictor.

    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import html
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from nextsong import pipeline
from nextsong.data import load_history
from nextsong.models import context_now
from nextsong.synth import make_history
from nextsong.wrapped import rewind

# ---------------------------------------------------------------------------
# Palette (checked for colour-blind separation and contrast on the dark surface)
# ---------------------------------------------------------------------------
SURFACE = "#1c0f2e"
PINK = "#f0479a"      # series 1
PURPLE = "#8f5cf7"    # series 2
TEXT = "#f6eaff"
TEXT_2 = "#bba6d6"
GRID = "rgba(246, 234, 255, 0.08)"
RAMP = ["#2a1745", "#6a2fb0", "#8f45d9", "#b46ef5", "#d9a3ff", "#f5d6ff"]  # one purple hue, dark -> light

st.set_page_config(page_title="Next Song Predictor", page_icon="🎧", layout="wide")

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2rem; max-width: 1200px; }}
  .hero {{
    background: linear-gradient(120deg, {PINK} 0%, #b14fe0 50%, {PURPLE} 100%);
    border-radius: 18px; padding: 26px 30px; margin-bottom: 1.2rem; color: white;
  }}
  .hero h1 {{ margin: 0; font-size: 2.1rem; color: white; }}
  .hero p {{ margin: .3rem 0 0; opacity: .92; font-size: 1.02rem; }}
  .tile {{
    background: #2a1745; border: 1px solid rgba(240, 71, 154, .25); border-radius: 14px;
    padding: 14px 16px;
  }}
  .tile .label {{ color: {TEXT_2}; font-size: .82rem; text-transform: uppercase; letter-spacing: .05em; }}
  .tile .value {{ color: {TEXT}; font-size: 1.7rem; font-weight: 700; margin-top: 2px; }}
  .pill {{
    display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem;
    background: rgba(240, 71, 154, .18); color: #ffc2e1; border: 1px solid rgba(240, 71, 154, .4);
  }}
  .stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
  .stTabs [data-baseweb="tab"] {{
    background: #2a1745; border-radius: 10px 10px 0 0; padding: 8px 16px;
  }}
  .stTabs [aria-selected="true"] {{ background: linear-gradient(120deg, {PINK}, {PURPLE}); color: white; }}
</style>
""", unsafe_allow_html=True)


def style(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif", size=13),
        hoverlabel=dict(bgcolor="#2a1745", bordercolor=PINK, font=dict(color=TEXT)),
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        barcornerradius=4,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT_2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT_2))
    return fig


def tile(col, label: str, value: str):
    col.markdown(f'<div class="tile"><div class="label">{label}</div><div class="value">{value}</div></div>',
                 unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data + training (cached so it runs once per dataset/settings)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_demo(min_seconds: int) -> pipeline.Result:
    return pipeline.run(make_history(), min_seconds=min_seconds)


@st.cache_resource(show_spinner=False)
def train_uploaded(_files: tuple, key: str, min_seconds: int, choices_only: bool) -> pipeline.Result:
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in _files:
            (Path(tmp) / Path(name).name).write_bytes(data)
        raw = load_history(tmp)
    return pipeline.run(raw, min_seconds=min_seconds, choices_only=choices_only)


with st.sidebar:
    st.markdown("### 🎛️ Your data")
    source = st.radio("Listening history", ["Demo data", "Upload my history"], label_visibility="collapsed")
    uploads = []
    if source == "Upload my history":
        uploads = st.file_uploader(
            "Spotify JSON files or a CSV (timestamp, artist, track)",
            type=["json", "csv"], accept_multiple_files=True)
    st.markdown("### ⚙️ Settings")
    min_seconds = st.slider("Ignore plays shorter than (seconds)", 0, 90, 30, 5)
    choices_only = st.toggle("Only songs I picked myself", value=False,
                             help="Drops autoplay. Needs Spotify's extended streaming history.")
    st.caption("Your files stay on this computer: they're read in memory and never uploaded anywhere.")

st.markdown("""
<div class="hero">
  <h1>🎧 Next Song Predictor</h1>
  <p>What will you play next? A model trained on your own listening history.</p>
</div>""", unsafe_allow_html=True)

try:
    with st.spinner("Training the models… (about a minute the first time)"):
        if source == "Demo data":
            res = train_demo(min_seconds)
        elif uploads:
            files = tuple((f.name, f.getvalue()) for f in uploads)
            key = hashlib.sha1(b"".join(d for _, d in files)).hexdigest()
            res = train_uploaded(files, key, min_seconds, choices_only)
        else:
            st.info("⬅️ Add your Spotify export files or a CSV in the sidebar to get started. "
                    "In Spotify: Account → Privacy settings → Download your data.")
            st.stop()
except (ValueError, FileNotFoundError) as e:
    st.error(f"Couldn't use that data: {e}")
    st.stop()

if source == "Demo data":
    st.markdown('<span class="pill">Demo data: generated listening history, not a real person</span>',
                unsafe_allow_html=True)
    st.write("")

plays = res.plays
tab_listen, tab_rewind, tab_predict, tab_score, tab_flow = st.tabs(
    ["🎶 Your listening", "🎁 Year Rewind", "🔮 Predict next song", "🏆 Model scoreboard", "🌊 Song flow"])

# ---------------------------------------------------------------------------
# Tab 1 — listening overview
# ---------------------------------------------------------------------------
with tab_listen:
    hours = plays["ms_played"].fillna(180_000).sum() / 3.6e6
    c = st.columns(5)
    tile(c[0], "Plays", f"{len(plays):,}")
    tile(c[1], "Songs", f"{plays['track'].nunique():,}")
    tile(c[2], "Artists", f"{plays['artist'].nunique():,}")
    tile(c[3], "Hours listened", f"{hours:,.0f}")
    tile(c[4], "Sessions", f"{plays['session'].nunique():,}")
    st.write("")

    st.markdown("##### Plays per week")
    weekly = plays.set_index("ts").resample("W")["track"].count()
    if len(weekly) > 3:
        weekly = weekly.iloc[1:-1]  # first and last weeks are only partly covered, so they dip
    fig = go.Figure(go.Scatter(
        x=weekly.index, y=weekly.values, mode="lines", line=dict(color=PINK, width=2),
        fill="tozeroy", fillcolor="rgba(240, 71, 154, 0.18)",
        hovertemplate="Week of %{x|%d %b %Y}<br><b>%{y} plays</b><extra></extra>"))
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(style(fig, 280), width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("##### Top artists")
        top = plays["artist"].value_counts().head(10)[::-1]
        fig = go.Figure(go.Bar(
            x=top.values, y=top.index, orientation="h", marker_color=PURPLE,
            hovertemplate="%{y}<br><b>%{x} plays</b><extra></extra>"))
        fig.update_layout(bargap=0.35)
        st.plotly_chart(style(fig, 380), width="stretch")
    with right:
        st.markdown("##### When you listen")
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        grid = (plays.assign(day=plays["ts"].dt.day_of_week, hour=plays["ts"].dt.hour)
                .pivot_table(index="day", columns="hour", values="track", aggfunc="count")
                .reindex(index=range(7), columns=range(24)).fillna(0))
        fig = go.Figure(go.Heatmap(
            z=grid.values, x=[f"{h:02d}:00" for h in range(24)], y=days,
            colorscale=[[i / (len(RAMP) - 1), c] for i, c in enumerate(RAMP)],
            xgap=2, ygap=2, colorbar=dict(title="Plays", tickfont=dict(color=TEXT_2)),
            hovertemplate="%{y} %{x}<br><b>%{z:.0f} plays</b><extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False, dtick=3)
        st.plotly_chart(style(fig, 380), width="stretch")

# ---------------------------------------------------------------------------
# Tab 2 — predict
# ---------------------------------------------------------------------------
with tab_rewind:
    R = rewind(plays)
    e = html.escape
    GRADS = [f"linear-gradient(160deg, {PINK}, {PURPLE})", "linear-gradient(200deg, #3b1670, #f0479a 120%)",
             f"linear-gradient(160deg, {PURPLE}, #2a1745)", "linear-gradient(140deg, #ff7ab8, #b14fe0 60%, #3b1670)"]

    def card(i: int, kicker: str, body: str) -> str:
        return (f'<div style="background:{GRADS[i % 4]};border-radius:20px;padding:22px 22px 18px;color:#fff;'
                f'min-height:250px;margin-bottom:16px">'
                f'<div style="font-size:.74rem;letter-spacing:.14em;text-transform:uppercase;opacity:.85">{e(kicker)}</div>'
                f'{body}</div>')

    big = lambda t: f'<div style="font-size:2.1rem;font-weight:800;line-height:1.05;margin:6px 0">{e(t)}</div>'
    mid = lambda t: f'<div style="font-size:1.25rem;font-weight:700;line-height:1.2;margin:4px 0">{e(t)}</div>'
    sub = lambda t: f'<div style="opacity:.92;margin:2px 0">{e(t)}</div>'
    rows = lambda items: "".join(
        f'<div style="display:flex;gap:10px;padding:5px 0;border-bottom:1px solid rgba(255,255,255,.16)">'
        f'<b>{i + 1}</b><span>{e(a)}<br><small style="opacity:.8">{e(b)}</small></span>'
        f'<span style="margin-left:auto;opacity:.85;font-size:.85rem">{e(c)}</span></div>'
        for i, (a, b, c) in enumerate(items))
    hour = R["peak_hour"]
    mv = R["favourite_move"]

    cards = [
        ("Time well spent", sub("You listened for") + big(f"{R['minutes']:,} minutes")
         + sub(f"That's {R['days']} whole days of music, across {R['plays']:,} plays.")),
        ("Your number one", sub("Your top artist was") + big(R["top_artists"][0]["name"])
         + sub(f"{R['top_artists'][0]['plays']:,} plays, {R['top_artist_share']}% of everything you played.")),
        ("Your top songs", rows([(s["name"], s["artist"], f"{s['plays']:,} plays") for s in R["top_songs"]])),
        ("Top artists", rows([(a["name"], f"{a['minutes']:,} minutes", f"{a['plays']:,} plays") for a in R["top_artists"]])),
        ("On repeat", sub(f"On {R['on_repeat']['date']} you played") + mid(R["on_repeat"]["name"])
         + sub(f"by {R['on_repeat']['artist']}") + big(f"{R['on_repeat']['count']} times") + sub("in a single day.")),
        ("Marathon", sub("Your longest listening session ran") + big(f"{R['longest_session']['minutes']:,} min")
         + sub(f"{R['longest_session']['songs']} songs back to back on {R['longest_session']['date']}.")),
        ("Your listening personality", sub("You're an") + big(R["persona"]) + sub(R["persona_text"])
         + sub(f"Peak hour {hour % 12 or 12}{'am' if hour < 12 else 'pm'} · busiest day {R['busiest_day']} · "
               f"biggest month {R['top_month']['name']} · {R['loyalty']}% of plays were your top 10 songs")),
    ]
    if mv["from"]:
        cards.append(("Your most predictable move", sub("After") + mid(mv["from"]) + sub(f"by {mv['from_artist']}, you went to")
                      + mid(mv["to"]) + sub(f"by {mv['to_artist']} — {mv['count']} times. That's what the model learns.")))

    st.markdown(f"##### Your year in music <small style='color:{TEXT_2}'>· {R['range'][0]} – {R['range'][1]}</small>",
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (kicker, body) in enumerate(cards):
        cols[i % 2].markdown(card(i, kicker, body), unsafe_allow_html=True)

with tab_predict:
    model = res.final
    tracks_by_pop = model.stats.ranked
    last = plays["track"].iloc[-1]
    choice = st.selectbox("🎵 You just played…", tracks_by_pop,
                          index=tracks_by_pop.index(last) if last in tracks_by_pop else 0,
                          help="Starts on the last song in your history. Type to search.")

    hist = plays
    if choice != last:
        tail = plays.iloc[-1]
        hist = pd.concat([plays, pd.DataFrame([{
            **tail.to_dict(), "ts": tail["ts"] + pd.Timedelta(minutes=3),
            "track": choice, "artist": model.stats.artist_of[choice]}])], ignore_index=True)
    ctx, _ = context_now(hist)
    scored = model.scored(ctx, 10)

    left, right = st.columns([3, 2])
    with left:
        st.markdown("##### Top 10 guesses for your next song")
        names = [t for t, _ in scored][::-1]
        vals = [s * 100 for _, s in scored][::-1]
        fig = go.Figure(go.Bar(
            x=vals, y=names, orientation="h", marker_color=PINK,
            text=[f"{v:.1f}%" for v in vals], textposition="outside", textfont=dict(color=TEXT_2),
            hovertemplate="%{y}<br><b>%{x:.1f}% of the model's confidence</b><extra></extra>"))
        fig.update_layout(bargap=0.3)
        fig.update_xaxes(title="Share of model confidence (%)", range=[0, max(vals) * 1.25])
        st.plotly_chart(style(fig, 420), width="stretch")
    with right:
        st.markdown("##### What you've played after it before")
        after = Counter()
        tr, ss = plays["track"].tolist(), plays["session"].tolist()
        for i in range(1, len(tr)):
            if tr[i - 1] == choice and ss[i] == ss[i - 1]:
                after[tr[i]] += 1
        if after:
            st.dataframe(pd.DataFrame(after.most_common(10), columns=["Next song", "Times"]),
                         hide_index=True, width="stretch")
        else:
            st.caption("You've never played anything straight after this song, so the model is "
                       "going on the artist, your recent favourites and the time of day.")
        st.caption("Scores are shares of the model's confidence across about 100 candidate songs, "
                   "so a 20% guess is a strong favourite.")

# ---------------------------------------------------------------------------
# Tab 3 — scoreboard
# ---------------------------------------------------------------------------
with tab_score:
    s = res.scores
    a = s.attrs
    c = st.columns(3)
    tile(c[0], "Predictions tested", f"{a['n']:,}")
    tile(c[1], "Same song again", f"{a['repeat_rate']:.0%}")
    tile(c[2], "Ceiling (songs seen before)", f"{a['coverage']:.0%}")
    st.write("")
    st.markdown(f"##### How often the real next song was in each model's guesses "
                f"<small style='color:{TEXT_2}'>· tested on your most recent 20% of sessions</small>",
                unsafe_allow_html=True)
    fig = go.Figure()
    for col, color, label in [("hit@1", PINK, "Top guess right"), ("hit@10", PURPLE, "In top 10")]:
        fig.add_bar(name=label, x=s.index, y=s[col] * 100, marker_color=color,
                    text=[f"{v:.0f}%" for v in s[col] * 100], textposition="outside",
                    textfont=dict(color=TEXT_2),
                    hovertemplate="%{x}<br>" + label + ": <b>%{y:.1f}%</b><extra></extra>")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(title="% of test predictions", range=[0, (s["hit@10"].max() * 100) * 1.2])
    st.plotly_chart(style(fig, 400), width="stretch")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("##### What the learned ranker relies on")
        imp = res.importance[::-1] * 100
        labels = {
            "p_trans": "How often it followed the last song", "log_trans": "Times it followed (count)",
            "log_skip": "Followed the song before last", "p_artist_trans": "Artist-to-artist flow",
            "same_artist": "Same artist as last song", "is_prev": "Is the same song again",
            "in_session": "Already played this session", "log_pop": "All-time plays",
            "log_recent": "Plays in your last 200", "log_hours_since": "Time since you last played it",
            "hour_affinity": "Usually played at this hour",
        }
        fig = go.Figure(go.Bar(
            x=imp.values, y=[labels.get(f, f) for f in imp.index], orientation="h",
            marker_color=[PURPLE if v >= 0 else "#5b4a73" for v in imp.values],
            hovertemplate="%{y}<br>Top-10 hit rate drops <b>%{x:.1f} pts</b> without it<extra></extra>"))
        fig.update_xaxes(title="Drop in top-10 hit rate when shuffled (points)")
        fig.update_layout(bargap=0.3)
        st.plotly_chart(style(fig, 400), width="stretch")
    with right:
        st.markdown("##### Full scores")
        st.dataframe((s * 100).round(1).rename(columns=lambda c: c.replace("hit@", "top-") + " %"),
                     width="stretch")
        st.caption("**new song** leaves out repeats of the same track, which are easy to guess. "
                   "**mrr@10** rewards ranking the right song higher up the list.")

# ---------------------------------------------------------------------------
# Tab 4 — song flow (artist -> artist transitions)
# ---------------------------------------------------------------------------
with tab_flow:
    st.markdown("##### Which artist you go to next")
    c1, c2 = st.columns([3, 2])
    n = c1.slider("Artists to show", 4, 12, 8)
    keep_same = c2.toggle("Include staying on the same artist", value=False,
                          help="Staying on one artist is the most common move, so it hides everything else.")
    top_artists = plays["artist"].value_counts().head(n).index.tolist()
    ar, ss = plays["artist"].tolist(), plays["session"].tolist()
    flows = Counter()
    for i in range(1, len(ar)):
        if ss[i] == ss[i - 1] and ar[i - 1] in top_artists and ar[i] in top_artists:
            if keep_same or ar[i] != ar[i - 1]:
                flows[(ar[i - 1], ar[i])] += 1
    idx = {a: i for i, a in enumerate(top_artists)}
    src = [idx[a] for (a, _), _ in flows.items()]
    dst = [idx[b] + n for (_, b), _ in flows.items()]
    vals = list(flows.values())
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=top_artists + top_artists, pad=14, thickness=16,
                  color=[PINK] * n + [PURPLE] * n, line=dict(color=SURFACE, width=2),
                  hovertemplate="%{label}<br><b>%{value} plays</b><extra></extra>"),
        link=dict(source=src, target=dst, value=vals, color="rgba(240, 71, 154, 0.38)",
                  hovertemplate="%{source.label} → %{target.label}<br><b>%{value} times</b><extra></extra>"),
    ))
    st.plotly_chart(style(fig, 520), width="stretch")
    st.caption("Left: the artist you were playing (pink). Right: the artist you played next (purple). "
               "Wider bands mean that move happens more often. Only moves within a session are counted.")
