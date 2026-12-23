"""Rebuild from the original Cricsheet IPL JSON archive."""
import json, sys, zipfile
from pathlib import Path
import pandas as pd

def balls(match_id, game):
    info = game["info"]
    for n, innings in enumerate(game["innings"], 1):
        if innings.get("super_over") or n > 2:
            continue
        target = innings.get("target", {})
        team = innings["team"]
        opposition = next(t for t in info["teams"] if t != team)
        score = innings.get("penalty_runs", {}).get("pre", 0)
        legal = wickets = 0
        for over in innings["overs"]:
            for ball in over["deliveries"]:
                extras = ball.get("extras", {})
                valid = int("wides" not in extras and "noballs" not in extras)
                runs = ball["runs"]
                score += runs["total"]
                legal += valid
                kinds = [w["kind"] for w in ball.get("wickets", [])]
                wickets += sum(k != "retired hurt" for k in kinds)
                credited = sum(k in {"bowled","caught","caught and bowled","hit wicket","lbw","stumped"} for k in kinds)
                yield (match_id, int(info["dates"][0][:4]), n, team, opposition, over["over"],
                       ball["batter"], ball["bowler"], runs["batter"], int("wides" not in extras),
                       valid, runs["total"], runs["batter"] + extras.get("noballs",0) + extras.get("wides",0),
                       credited, info["outcome"].get("winner"), info["toss"]["winner"], info["toss"]["decision"],
                       info["venue"], score, legal, wickets, target.get("runs"), info["outcome"].get("method"),
                       target.get("overs",info["overs"]))

if __name__ == "__main__":
    root = Path(__file__).parent
    columns = """match_id year innings batting_team bowling_team over batter bowler runs_batter
    balls_faced valid_ball runs_total runs_bowler bowler_wicket match_won_by toss_winner
    toss_decision venue team_runs team_balls team_wicket runs_target method overs""".split()
    with zipfile.ZipFile(sys.argv[1]) as z:
        (root/"CRICSHEET-LICENSE.txt").write_bytes(z.read("LICENSE.txt"))
        rows = (row for f in sorted(z.namelist()) if f.endswith(".json")
                for row in balls(int(f[:-5]), json.loads(z.read(f))))
        frame = pd.DataFrame.from_records(rows, columns=columns)
    for col in frame:
        if frame[col].dtype == "int64":
            frame[col] = pd.to_numeric(frame[col], downcast="integer")
        elif col in {"batter","bowler","venue","method","toss_decision"}:
            frame[col] = frame[col].astype("category")
    print(frame.match_id.nunique(), len(frame), frame.runs_total.sum())
    frame.to_parquet(root/"deliveries.parquet", compression="zstd", index=False)
