"""S14 Hat Search Strategies: the post-hoc stage, added after the screen was read (rule.json `post`).

    python -B -m citysim.hatsearch_post --procs 4
    -> experiment_results/hat_search/post/runs.jsonl

The screen's clearest lever for the swarm was how fast the screens turn round the pilot (still 109 s, panned 53 s,
turning at 10 deg/s 52 s, at 20 deg/s 40 s). The pre-registered stages fly 10 and 20 deg/s only, so this stage asks
whether the trend goes on: the wrap with the screens turning at 30 and 45 deg/s, on the main stage's first two draws
(paired with the main stage's wrap_spin20 on the same trials). It is exploratory: it chooses nothing and enters no
verdict. Its module is separate so the running stages' pools never re-import a changed hatsearch.py.

The model has no cost for watching a moving picture (no blur, no tracking), so a faster turn is an upper bound on what
a pilot would get from it.
"""
if __name__ == "__main__" and __package__ in (None, ""):
    import os.path as _p
    import sys as _s
    _s.path[0] = _p.dirname(_p.dirname(_p.abspath(__file__)))

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402

from citysim import hatsearch as H  # noqa: E402

POST = {"swarm": ["wrap_spin20@rate=30", "wrap_spin20@rate=45"]}
POST_DRAWS = H.MAIN_DRAWS[:2]


def jobs():
    ks = H.site_ids()
    return H.interleave(*[H.jobs_for(c, names, ks, POST_DRAWS, "post") for c, names in POST.items()])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    H.run("post", jobs(), a.procs)


if __name__ == "__main__":
    main()
