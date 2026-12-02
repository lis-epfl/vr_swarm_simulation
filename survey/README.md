# NASA-TLX survey (raw TLX)

A small local web app for the raw NASA-TLX workload survey. The participant fills it in on the lab PC directly
after the Unity trials. It is not part of Unity.

## Use

1. After the participant's last trial, stop Play in Unity.
2. Double-click `survey\NASA-TLX.cmd` (or run `python survey\nasa_tlx.py`).
   The page opens in a Microsoft Edge app window.
3. Read the grey strip at the top of the page. It shows the participant, the condition and the trial of the newest
   Unity run. Orange notes tell you when something is not as expected (an old run, a test ID such as `AAAA`, a run
   that already has a TLX result, a run that Unity did not finish).
4. If the run is wrong, click **Change** and choose another run, or choose **No run: type an ID**.
5. Give the PC to the participant. The first screen shows NASA's description of each scale, because NASA's
   procedure has the participant read them before the ratings. The participant then rates the six scales. The **?**
   button on each scale shows its description again. **Submit** stays off until all six scales have a mark.
6. After the save, the console shows the raw TLX score and the six ratings. The app stops after 3 s.
   Use `--keep` to keep it open for more participants (reload the page for each one).

The console window shows the same run information when the app starts.

## Results

Both files are in the experiment folder
(`%USERPROFILE%\AppData\LocalLow\UAVS@BERKELEY\DroneSim\experiment`):

| File | Content |
|---|---|
| `<run stem>_tlx.json` | The result, beside the run it belongs to. `analyse.py group` and `archive` move it with the run. |
| `tlx_log.csv` | One row for each submission (`;` as the delimiter). The app adds rows and never deletes them. |

Each rating is 0 to 100 in steps of 5 (21 marks on each scale). For Performance, 0 is "Perfect" and 100 is
"Failure", so a high value means high workload on all six scales. `rawTlx` is the mean of the six ratings.

A second submission for the same run replaces its JSON file. The log keeps both rows. If the root has no run, the
result goes into `TLX_<PID>_<date>_<time>.json` and the log.

If `tlx_log.csv` is open in Excel, the app cannot add the row. The JSON file still holds the result, and the
console says so.

## Options

```
python survey\nasa_tlx.py [--root DIR] [--port 8770] [--no-browser] [--keep]
```

The app accepts connections from this PC only (`127.0.0.1`). It needs Python 3.7 or later and no extra packages.

## Agreement with the NASA-TLX

Checked on 2026-12-02 against an image of NASA's paper form and the scale definitions in their original wording:

- The six names, questions and end labels are the paper form's words (Performance: "Perfect" at the left,
  "Failure" at the right). Do not change them: the validity of the instrument depends on them.
- Each scale has 21 marks with a taller centre mark and no numbers, as on the form. The ratings are 0 to 100 in
  steps of 5.
- The scales are in the form's order, on one screen.
- The participant reads the scale definitions before the ratings, and can see them again with **?**.
- The score is the raw TLX: the mean of the six ratings, with no pairwise weighting.

Points for the study protocol:

- The marker always lands on one of the 21 marks. On paper, a participant can put a mark between two marks and the
  experimenter scores it. The recorded value is the same kind of value (steps of 5), and the participant sees
  exactly what is recorded.
- Screen versions of the TLX can give different scores from the paper form. Give every participant this same version,
  and state in the paper that the survey was on a computer.
- If the participant flew several trials before the survey, tell them which task to rate (for example, "all the
  flights of today").
