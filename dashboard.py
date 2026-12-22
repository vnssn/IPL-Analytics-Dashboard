"""Interactive IPL analysis from delivery records."""
from pathlib import Path
import os
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier

st.set_page_config(page_title="IPL | Crease", layout="wide")
source = Path(__file__).with_name("deliveries.parquet")

@st.cache_resource
def load(path, stamp):
    df = pd.read_parquet(path)
    df.loc[df.wicket_kind=="retired out","bowler_wicket"] = 0
    df.loc[df.match_won_by=="Unknown","match_won_by"] = None
    names = {"Rising Pune Supergiants":"Rising Pune Supergiant","Royal Challengers Bangalore":"Royal Challengers Bengaluru",
             "Delhi Daredevils":"Delhi Capitals", "Kings XI Punjab":"Punjab Kings"}
    for key in ["batting_team","bowling_team","match_won_by","toss_winner"]:
        df[key] = df[key].replace(names)
    df["phase"] = pd.cut(df.over, [-1,5,14,20], labels=["Powerplay","Middle","Death"])
    return df[df.innings.isin([1,2])]

def outcomes(df):
    return df.match_won_by.notna()

@st.cache_resource
def train(path, stamp):
    data = load(path, stamp)
    chase = data[(data.innings == 2) & data.method.isna() & (data.overs == 20)
                 & data.match_won_by.notna() & data.runs_target.notna()].copy()
    chase["needed"] = chase.runs_target - chase.team_runs
    chase["left"] = 120 - chase.team_balls
    chase["wickets"] = 10 - chase.team_wicket
    chase = chase[(chase.needed > 0) & (chase.left > 0) & (chase.wickets > 0) & (chase.valid_ball == 1)]
    x = chase[["needed","left","wickets","runs_target"]].to_numpy()
    y = (chase.match_won_by == chase.batting_team).to_numpy()
    hold = chase.year == chase.year.max()
    model = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=12, random_state=7, early_stopping=False)
    model.fit(x[~hold], y[~hold])
    return model, model.score(x[hold], y[hold]), chase.year.max()

def bars(df, x, y, title, color=None):
    fig = px.bar(df, x=x, y=y, color=color, barmode="group", title=title,
                 color_discrete_sequence=["#0d9488","#f97316","#5264cb"])
    fig.update_layout(height=340, margin=dict(l=5,r=5,t=48,b=10))
    st.plotly_chart(fig, width="stretch")

if not source.exists():
    st.error("Missing deliveries.parquet.")
    st.stop()
stamp = source.stat().st_mtime
data = load(source, stamp)
st.sidebar.caption("[Dataset source · IPL-Analytics-Dashboard](https://github.com/AyushRaj2506/IPL-Analytics-Dashboard)")
st.sidebar.title("Crease / IPL")
page = st.sidebar.radio("Analysis", ["Season overview","Head to head","Players","Match phases","Chase predictor"])
st.title(page)
if page == "Chase predictor":
    st.caption("Standard 20-over chases · excludes revised targets · all seasons")
    a,b,c,d = st.columns(4)
    target = a.number_input("Target",1,400,185)
    score = b.number_input("Runs scored",0,400,110)
    balls = c.number_input("Balls left",0,120,48)
    wickets = d.number_input("Wickets left",0,10,6)
    model, acc, year = train(source,stamp)
    need = target-score
    probability = 1.0 if need <= 0 else 0.0 if not wickets or not balls else model.predict_proba([[need,balls,wickets,target]])[0,1]
    st.metric("Estimated chance of reaching target",f"{probability:.1%}")
    st.progress(float(probability))
    if balls and need>0 and wickets:
        st.write(f"{need} needed from {balls} balls · required rate {6*need/balls:.2f} per over")
    st.caption(f"Gradient boosting trained on seasons before {year}. Accuracy on {year} delivery states: {acc:.1%}. Estimates may be unreliable for unusual scores.")
    st.stop()

lo,hi = int(data.year.min()),int(data.year.max())
start,end = st.sidebar.slider("Seasons",lo,hi,(lo,hi))
df = data if (start,end)==(lo,hi) else data[data.year.between(start,end)]
teams = sorted(df.batting_team.unique())
if page == "Head to head":
    a,b = st.columns(2)
    home = a.selectbox("Team", teams)
    away = b.selectbox("Opponent",[t for t in teams if t!=home])
    df = df[df.batting_team.isin([home,away]) & df.bowling_team.isin([home,away])]
elif page in ["Players","Match phases"]:
    team = st.sidebar.selectbox("Team",["All teams"]+teams)
    side = st.sidebar.radio("Discipline",["Batting","Bowling"])
    batting = side=="Batting"
    if team!="All teams":
        df = df[df["batting_team" if batting else "bowling_team"]==team]
if df.empty:
    st.info("No matches in this selection. Try a wider season range.")
    st.stop()
matches = df.drop_duplicates("match_id")
if page=="Season overview":
    a,b,c,d=st.columns(4)
    a.metric("Matches",len(matches))
    b.metric("Runs",f"{df.runs_total.sum():,}")
    c.metric("Sixes",int((df.runs_batter==6).sum()))
    decided = matches[outcomes(matches)]
    d.metric("Toss winner also won",f"{(decided.match_won_by==decided.toss_winner).mean():.1%}")
    bars(df.groupby("year",as_index=False).runs_total.sum(),"year","runs_total","Runs by season")
    st.subheader("Busiest grounds")
    st.dataframe(matches.venue.cat.remove_unused_categories().value_counts().head(10).rename("Matches"),width="stretch")
elif page=="Head to head":
    for col,t in zip(st.columns(2),[home,away]):
        col.metric(t,int((matches.match_won_by==t).sum()),"wins",delta_color="off")
    bars(matches.fillna({"match_won_by":"No winner"}).groupby(["year","match_won_by"]).size().reset_index(name="wins"),"year","wins","Results by year","match_won_by")
    st.dataframe(matches[["year","venue","toss_winner","toss_decision","match_won_by"]].sort_values("year",ascending=False),hide_index=True,width="stretch")
else:
    person = "batter" if batting else "bowler"
    key = person if page=="Players" else "phase"
    table = df.groupby(key,observed=True).agg(Matches=("match_id","nunique"),Runs=("runs_batter" if batting else "runs_bowler","sum"),Balls=("balls_faced" if batting else "valid_ball","sum"),Wickets=("bowler_wicket","sum"))
    rate = "Strike rate" if batting else "Economy"
    table[rate] = (table.Runs*(100 if batting else 6)/table.Balls.where(table.Balls>0)).round(2)
    if batting:
        table = table.drop(columns="Wickets")
    if page=="Players":
        threshold=st.slider("Minimum balls",0,500,60,10)
        table=table[table.Balls>=threshold].sort_values("Runs" if batting else "Wickets",ascending=False)
        if not table.empty:
            player=st.selectbox("Player",table.index)
            metric="runs_batter" if batting else "bowler_wicket"
            bars(df[df[person]==player].groupby("year",as_index=False)[metric].sum(),"year",metric,player)
    else:
        bars(table.reset_index(),key,rate,rate+" by phase")
        st.caption("Powerplay 1–6 · Middle 7–15 · Death 16–20. Fixed bands also apply to shortened matches.")
    st.dataframe(table,width="stretch")
    st.download_button("Download table",table.to_csv(),file_name="ipl.csv")

