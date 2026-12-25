"""Starts the loop on this machine, or lets you look at a run and answer its questions.

    python run_loop.py --dry-run                       4 rounds with a scripted stand-in model (no GPU)
    python run_loop.py --base e4b --run-name my_run    the real loop on one GPU, until you stop it
    python run_loop.py --run-name my_run --status      where the run stands
    python run_loop.py --run-name my_run --answer 7 reject "why"   answer a round that waits for a human

By default nothing leaves this machine except the model download and, when the model asks for one, a web search.
See docs/setup.md for the packages and for the optional desk.
"""
import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BASES = {"e4b": "unsloth/gemma-4-E4B-it", "31b": "unsloth/gemma-4-31B-it"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", choices=sorted(BASES), default="e4b", help="e4b needs one 16 GB GPU, 31b needs two")
    p.add_argument("--run-name", default="run1", help="the same name carries on with the same run")
    p.add_argument("--preset", choices=("quick", "full"), default="quick", help="all published rounds used quick")
    p.add_argument("--runs", default=os.path.join(HERE, "runs"), help="folder where runs are saved")
    p.add_argument("--rounds", type=int, default=None, help="stop after this many rounds")
    p.add_argument("--dry-run", action="store_true", help="scripted stand-in model, to see the steps without a GPU")
    p.add_argument("--status", action="store_true")
    p.add_argument("--answer", nargs="+", metavar=("ROUND", "DECISION"), help="ROUND accept|reject|keep|revert|stop [note]")
    a = p.parse_args()

    from loop import core as C, runner as R
    # An optional desk (your own server) for reports, questions and saved state. Empty means offline.
    url, token = os.environ.get("LOOP_DESK_URL", ""), os.environ.get("LOOP_TOKEN", "")
    if not (url and token):
        url = token = ""
    preset = "tiny" if a.dry_run else a.preset
    name = a.run_name + ("_dry" if a.dry_run and not a.run_name.endswith("_dry") else "")
    model = BASES[a.base]
    rank = C.base_spec(model)["lora_r"]
    S = dict(base=os.path.abspath(a.runs), run_name=name, preset=preset, desk_url=url, desk_token=token, code_dir=HERE,
             host="this machine", base_model=model, cfg={"lora_r": rank}, max_rounds=a.rounds or (4 if a.dry_run else None))
    active = R.active_run(S)
    cfg = C.Config(run_dir=os.path.join(S["base"], active), run_name=active, preset=preset, desk_url=url,
                   desk_token=token, lora_r=rank)
    if a.status:
        return C.status(cfg)
    if a.answer:
        if len(a.answer) < 2:
            p.error("--answer needs a round number and a decision")
        return C.answer_here(cfg, int(a.answer[0]), a.answer[1], " ".join(a.answer[2:]))
    os.makedirs(S["base"], exist_ok=True)
    if a.dry_run:
        from loop import selftest
        selftest._record_answers()
        engine = selftest.Fake()
    else:
        engine = C.UnslothEngine(cfg, model_name=model)
    print("Loop ended:", R.run_forever(S, engine))
    C.status(cfg)


if __name__ == "__main__":
    main()
