"""NASA-TLX (raw) survey, for a participant directly after their Unity trials.

A small local web app, outside Unity. It finds the participant by itself: the newest run that ExperimentRecorder
wrote at the root of the experiment folder (runs stay there until `analyse.py group` moves them). The page shows the
six NASA-TLX scales; the result is saved beside that run as <stem>_tlx.json, and one row per submission goes into
tlx_log.csv at the experiment root.

    python survey/nasa_tlx.py                 # or double-click survey/NASA-TLX.cmd
    python survey/nasa_tlx.py --keep          # stay open after a save (several participants in a row)
    python survey/nasa_tlx.py --root D:/x     # another experiment folder

Standard library only, Python 3.7 or later: the default `python` on the lab PC is 3.7 with no tkinter or pandas.
The server listens on 127.0.0.1 only. See survey/README.md.

Files it writes, both in the experiment folder:
  <stem>_tlx.json   the result for the run it belongs to. analyse.py's RUN_FILE_RE matches the name, so `group` and
                    `archive` move it with the run. A second submission for the same run replaces it.
  tlx_log.csv       every submission, one row each, never rewritten (';'-delimited, as the recorder's CSVs).
With no run at the root the experimenter types the ID, and the result goes to TLX_<PID>_<date>_<time>.json (a name
analyse.py does not take for a run) and the log.
"""
import argparse
import datetime
import errno
import json
import os
import re
import subprocess
import sys
import threading
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# 1.1: a definitions screen comes before the scales (NASA's procedure: the definitions are read before rating).
APP_VERSION = "1.1"
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "nasa_tlx.html")

# analyse.py's DEFAULT_ROOT: Unity's persistentDataPath + /experiment (ExperimentRecorder.OpenSession).
DEFAULT_ROOT = os.path.join(os.path.expanduser("~"), "AppData", "LocalLow", "UAVS@BERKELEY", "DroneSim",
                            "experiment")
DEFAULT_PORT = 8770

# Keep in step with analyse.py's STEM_RE (a run stem is PID_tN_Condition_YYYYMMDD_HHMMSS).
STEM_RE = re.compile(r"^([A-Za-z0-9]+)_t(\d+)_([A-Za-z]+)_(\d{8})_(\d{6})$")
PID_RE = re.compile(r"^[A-Za-z0-9]{1,16}$")      # the stem's PID field
SESSION_SUFFIX = "_session.json"
TLX_SUFFIX = "_tlx.json"                         # letters only after the stem, so RUN_FILE_RE takes it for the run
LOG_NAME = "tlx_log.csv"

SCALES = ["mental", "physical", "temporal", "performance", "effort", "frustration"]
VALID_RATINGS = set(range(0, 101, 5))            # 21 marks
CONDITION_NAMES = {"SingleDrone": "Single Drone", "SingleSphere": "360 Drone", "Swarm": "Swarm"}
TEST_PIDS = {"AAAA", "XXXX"}                     # ExperimentRecorder / ExperimentManager defaults
OLD_RUN_HOURS = 3.0
STOP_AFTER_SAVE_S = 3.0

INSTRUMENT = ("NASA-TLX, raw (unweighted) scores (Hart & Staveland 1988; Hart 2006). Six 21-mark scales scored "
              "0-100 in steps of 5; Performance 0 = Perfect, 100 = Failure, so higher is more workload on every "
              "scale. rawTlx = mean of the six.")
# Do not change these columns: tlx_log.csv keeps the header it was created with, so a new column would shift every
# later row against it. A new field goes into the JSON only.
LOG_COLUMNS = ["submittedIso", "participantId", "trialNumber", "condition", "runStem"] + SCALES + \
              ["rawTlx", "secondsToComplete", "source", "file", "appVersion"]


# ============================================================================= runs on disk

def list_runs(root):
    """Every run at the root (subfolders are tests or the archive), newest first."""
    runs = []
    try:
        names = os.listdir(root)
    except OSError:
        return runs
    for name in names:
        if not name.endswith(SESSION_SUFFIX):
            continue
        stem = name[:-len(SESSION_SUFFIX)]
        m = STEM_RE.match(stem)
        if not m:
            continue
        try:
            start = datetime.datetime.strptime(m.group(4) + m.group(5), "%Y%m%d%H%M%S")
        except ValueError:
            continue
        finalized = None                      # None: the file could not be read
        try:
            with open(os.path.join(root, name), encoding="utf-8") as f:
                # absent = a run before 2026-11-03, whose file was only written at the end
                finalized = bool(json.load(f).get("finalized", True))
        except (OSError, ValueError):
            pass
        tlx_path = os.path.join(root, stem + TLX_SUFFIX)
        tlx_saved = None
        if os.path.exists(tlx_path):
            tlx_saved = datetime.datetime.fromtimestamp(os.path.getmtime(tlx_path))
        runs.append(dict(stem=stem, pid=m.group(1).upper(), trial=int(m.group(2)), condition=m.group(3),
                         start=start, finalized=finalized, tlx_saved=tlx_saved))
    runs.sort(key=lambda r: (r["start"], r["stem"]), reverse=True)
    return runs


def age_text(minutes):
    minutes = max(0, int(round(minutes)))
    if minutes < 60:
        return "%d min ago" % minutes
    h, m = divmod(minutes, 60)
    if h < 48:
        return "%d h %02d min ago" % (h, m)
    return "%d days ago" % (h // 24)


def pid_warnings(pid):
    return ["%s is a test ID, not a participant's." % pid] if pid.upper() in TEST_PIDS else []


def run_warnings(run, now):
    w = []
    age_min = (now - run["start"]).total_seconds() / 60.0
    if age_min > OLD_RUN_HOURS * 60:
        w.append("This run started %s. Check that it is the participant who just flew." % age_text(age_min))
    w += pid_warnings(run["pid"])
    if run["tlx_saved"] is not None:
        w.append("This run already has a TLX result (saved %s). A new one replaces it; tlx_log.csv keeps both."
                 % run["tlx_saved"].strftime("%d %b %H:%M"))
    if run["finalized"] is False:
        w.append("Unity has not finished this run.")
    elif run["finalized"] is None:
        w.append("The run's session file could not be read.")
    return w


def run_json(run, now):
    return OrderedDict([
        ("stem", run["stem"]),
        ("pid", run["pid"]),
        ("trial", run["trial"]),
        ("condition", run["condition"]),
        ("conditionName", CONDITION_NAMES.get(run["condition"], run["condition"])),
        ("start", run["start"].strftime("%Y-%m-%d %H:%M")),
        ("startClock", run["start"].strftime("%H:%M")),
        ("startDay", run["start"].strftime("%d %b")),
        ("age", age_text((now - run["start"]).total_seconds() / 60.0)),
        ("hasTlx", run["tlx_saved"] is not None),
        ("warnings", run_warnings(run, now)),
    ])


def participant_runs(runs, pid, day):
    """The root runs of this participant on that day, oldest first: what the one TLX covers."""
    return [r["stem"] for r in sorted(runs, key=lambda r: r["start"])
            if r["pid"] == pid and r["start"].strftime("%Y%m%d") == day]


# ============================================================================= saving

def local_iso(dt):
    return dt.astimezone().isoformat(timespec="seconds")


def write_atomic(path, text):
    """Write to a temporary name and rename, so a stop part way leaves the old file or the new one, never half."""
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_log(root, rec, file_name):
    path = os.path.join(root, LOG_NAME)
    row = [rec["submittedIso"], rec["participantId"], rec["trialNumber"], rec["condition"], rec["runStem"]] + \
          [rec["ratings"][k] for k in SCALES] + \
          [rec["rawTlx"], rec["secondsToComplete"], rec["source"], file_name, rec["appVersion"]]
    line = ";".join("" if v is None else str(v).replace(";", ",") for v in row) + "\n"
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", encoding="utf-8", newline="") as f:
        if new:
            f.write(";".join(LOG_COLUMNS) + "\n")
        f.write(line)          # one write: a row is either there or not
        f.flush()
        os.fsync(f.fileno())
    return path


class BadRequest(Exception):
    pass


def build_record(root, body, now):
    """Check a submission and turn it into the record that is saved. Raises BadRequest."""
    if not isinstance(body, dict):
        raise BadRequest("the request is not a JSON object")
    ratings = body.get("ratings")
    if not isinstance(ratings, dict) or sorted(ratings) != sorted(SCALES):
        raise BadRequest("ratings must have exactly the six scales")
    clean = OrderedDict()
    for k in SCALES:
        v = ratings[k]
        if isinstance(v, bool) or not isinstance(v, int) or v not in VALID_RATINGS:
            raise BadRequest("rating %s=%r is not one of 0, 5, ..., 100" % (k, v))
        clean[k] = v

    runs = list_runs(root)
    stem = body.get("runStem")
    if stem:
        run = next((r for r in runs if r["stem"] == stem), None)
        if run is None:
            raise BadRequest("run %s is not at the root of %s" % (stem, root))
        pid, trial, condition, finalized = run["pid"], run["trial"], run["condition"], run["finalized"]
        day = run["start"].strftime("%Y%m%d")
        source = "latest run" if runs and runs[0]["stem"] == stem else "chosen run"
    else:
        pid = str(body.get("participantId") or "").strip().upper()
        if not PID_RE.match(pid):
            raise BadRequest("a typed participant ID must be 1-16 letters or digits")
        stem, trial, condition, finalized = None, None, None, None
        day = now.strftime("%Y%m%d")
        source = "typed ID"

    try:
        elapsed = float(body.get("elapsedSec"))
        if not (0 <= elapsed < 24 * 3600):
            raise ValueError
    except (TypeError, ValueError):
        elapsed = None
    opened = now - datetime.timedelta(seconds=elapsed) if elapsed is not None else None
    try:
        reading = float(body.get("definitionsSec"))
        if not (0 <= reading < 24 * 3600):
            raise ValueError
    except (TypeError, ValueError):
        reading = None

    rec = OrderedDict([
        ("participantId", pid),
        ("trialNumber", trial),
        ("condition", condition),
        ("runStem", stem),
        ("runFinalized", finalized),
        ("source", source),
        ("participantRuns", participant_runs(runs, pid, day)),
        ("ratings", clean),
        ("rawTlx", round(sum(clean.values()) / float(len(SCALES)), 2)),
        ("openedIso", local_iso(opened) if opened else None),
        ("submittedIso", local_iso(now)),
        ("secondsToComplete", round(elapsed, 1) if elapsed is not None else None),
        # part of secondsToComplete spent on the definitions screen (absent in appVersion 1.0, which had none)
        ("secondsOnDefinitions", round(reading, 1) if reading is not None else None),
        ("instrument", INSTRUMENT),
        ("appVersion", APP_VERSION),
    ])
    return rec


def save(root, rec, now):
    """Write the record's JSON (the record), then its log row (an index). Returns (json path, log error or None)."""
    if rec["runStem"]:
        name = rec["runStem"] + TLX_SUFFIX
    else:
        name = "TLX_%s_%s.json" % (rec["participantId"], now.strftime("%Y%m%d_%H%M%S"))
    path = os.path.join(root, name)
    write_atomic(path, json.dumps(rec, indent=4) + "\n")
    log_error = None
    try:
        append_log(root, rec, name)
    except OSError as e:          # most often: tlx_log.csv is open in Excel
        log_error = "%s (%s)" % (LOG_NAME, e)
    return path, log_error


# ============================================================================= server

class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind the same port and share its connections, so a second launch
    # would not notice the first; without it the bind fails and main() opens the running app instead.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


class App(object):
    def __init__(self, root, keep):
        self.root = root
        self.keep = keep
        self.lock = threading.Lock()
        self.server = None


class Handler(BaseHTTPRequestHandler):
    app = None            # set in main
    server_version = "nasa-tlx/" + APP_VERSION

    def log_message(self, fmt, *args):   # quiet console: the experimenter reads it
        pass

    def send_bytes(self, code, data, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, code, obj):
        self.send_bytes(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            with open(PAGE, "rb") as f:
                self.send_bytes(200, f.read(), "text/html; charset=utf-8")
        elif path == "/api/context":
            now = datetime.datetime.now()
            runs = list_runs(self.app.root)
            self.send_json(200, OrderedDict([
                ("root", self.app.root),
                ("rootExists", os.path.isdir(self.app.root)),
                ("latest", runs[0]["stem"] if runs else None),
                ("runs", [run_json(r, now) for r in runs]),
                ("testPids", sorted(TEST_PIDS)),
                ("appVersion", APP_VERSION),
            ]))
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/submit":
            self.send_json(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 64 * 1024:
                raise BadRequest("missing or oversized body")
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8"))
            except ValueError:
                raise BadRequest("the body is not JSON")
            with self.app.lock:
                now = datetime.datetime.now()
                rec = build_record(self.app.root, body, now)
                path, log_error = save(self.app.root, rec, now)
        except BadRequest as e:
            print("\n[!] Submission refused: %s" % e)
            self.send_json(400, {"ok": False, "error": str(e)})
            return
        except Exception as e:                        # noqa: BLE001 -- told to the page and the console
            print("\n[!] Could not save the result: %s: %s" % (type(e).__name__, e))
            self.send_json(500, {"ok": False, "error": "%s: %s" % (type(e).__name__, e)})
            return

        report(rec, path, log_error, self.app.root)
        self.send_json(200, {"ok": True, "file": os.path.basename(path), "logError": log_error})
        if not self.app.keep:
            print("The app stops in %.0f s. Run it again for the next participant." % STOP_AFTER_SAVE_S)
            threading.Timer(STOP_AFTER_SAVE_S, self.app.server.shutdown).start()
        else:
            print("Still open (--keep). Reload the page for the next participant; Ctrl+C stops it.")


def report(rec, path, log_error, root):
    who = rec["participantId"]
    if rec["runStem"]:
        who += " (%s, trial %s)" % (CONDITION_NAMES.get(rec["condition"], rec["condition"]), rec["trialNumber"])
    print("\nSaved %s: raw TLX %s" % (who, rec["rawTlx"]))
    print("  " + "  ".join("%s %d" % (k, rec["ratings"][k]) for k in SCALES))
    print("  -> %s" % path)
    if log_error:
        print("  [!] Could not add the row to %s. The result is safe in the file above." % log_error)
    else:
        print("  -> %s" % os.path.join(root, LOG_NAME))


def print_start(root, url):
    print("NASA-TLX survey %s" % APP_VERSION)
    print("Experiment folder: %s" % root)
    if not os.path.isdir(root):
        print("  [!] The folder does not exist. Type the participant ID on the page, or pass --root.")
    now = datetime.datetime.now()
    runs = list_runs(root)
    if runs:
        r = runs[0]
        print("Newest run: %s" % r["stem"])
        print("  participant %s, %s, trial %d, started %s (%s)"
              % (r["pid"], CONDITION_NAMES.get(r["condition"], r["condition"]), r["trial"],
                 r["start"].strftime("%H:%M"), age_text((now - r["start"]).total_seconds() / 60.0)))
        for w in run_warnings(r, now):
            print("  [!] %s" % w)
    else:
        print("  [!] No run at the root. Type the participant ID on the page.")
    print("Page: %s" % url)
    print("Ctrl+C stops the app.")


EDGE_PATHS = [
    os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Microsoft", "Edge", "Application",
                 "msedge.exe"),
    os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Microsoft", "Edge", "Application",
                 "msedge.exe"),
]


def open_page(url):
    """An Edge app window (no address bar or tabs), maximized; else the default browser."""
    for edge in EDGE_PATHS:
        if os.path.exists(edge):
            try:
                subprocess.Popen([edge, "--app=" + url, "--start-maximized", "--new-window"])
                return
            except OSError:
                break
    webbrowser.open(url)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT, help="experiment folder (default: Unity's persistentDataPath)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-browser", action="store_true", help="do not open the page")
    ap.add_argument("--keep", action="store_true", help="stay open after a save")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)   # the console shows each line at once, even through a pipe
    except (AttributeError, ValueError):
        pass

    root = os.path.abspath(os.path.expanduser(a.root))
    url = "http://127.0.0.1:%d/" % a.port
    app = App(root, a.keep)
    Handler.app = app
    try:
        server = Server(("127.0.0.1", a.port), Handler)
    except OSError as e:
        if e.errno in (errno.EADDRINUSE, 10048) or getattr(e, "winerror", None) == 10048:
            print("Port %d is in use: the TLX app is probably open already. Opening %s" % (a.port, url))
            if not a.no_browser:
                open_page(url)
            return 0
        raise
    app.server = server
    print_start(root, url)
    if not a.no_browser:
        open_page(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
