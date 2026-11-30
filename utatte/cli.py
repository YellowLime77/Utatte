"""Command line entry point: ``utatte serve | train | analyze | import-gtsinger | bench-align | train-aligner``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import webbrowser
from pathlib import Path


def _free_port(host: str, port: int, tries: int = 30) -> int:
    import socket

    for p in range(port, port + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    raise SystemExit(f"No free port in {port}-{port + tries - 1}")


def cmd_serve(args):
    import uvicorn

    import socket
    import subprocess
    from contextlib import ExitStack

    hosts = [args.host]
    if args.tailnet:
        import ipaddress
        try:
            status = json.loads(subprocess.check_output(["tailscale", "status", "--json"], timeout=8))
            address = next(ip for ip in status["Self"]["TailscaleIPs"] if ipaddress.ip_address(ip).version == 4)
            if status["BackendState"] == "Running" and address not in hosts and args.host != "0.0.0.0":
                hosts.append(address)
        except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError) as exc:
            print(f"Tailscale unavailable ({exc}). Starting locally.", file=sys.stderr)
    port = _free_port(args.host, args.port)
    if port != args.port:
        print(f"Port {args.port} is busy, using {port}")
    url = f"http://{args.host}:{port}"
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Utatte running at {url}", flush=True)
    with ExitStack() as stack:
        sockets = []
        for host in hosts:
            sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            sock.bind((host, port))
            sockets.append(sock)
            if host != args.host:
                print(f"Open on your Tailnet: http://{host}:{port}", flush=True)
        server = uvicorn.Server(uvicorn.Config("utatte.server.app:app", log_level="info"))
        server.run(sockets=sockets)


def cmd_analyze(args):
    from . import pipeline, store

    audio = Path(args.audio)
    lyrics = Path(args.lyrics).read_text("utf-8-sig") if args.lyrics else ""
    out_dir = Path(args.workdir or (store.data_dir() / "cli" / audio.stem))
    model = None if args.model in (None, "rules") else args.model
    res = pipeline.run(audio, out_dir / "analysis", lyrics, model, language=args.language,
                       progress=lambda p, m: print(f"[{p:4.0%}] {m}", file=sys.stderr))
    labels = {l["id"]: l for l in res["labels"]}
    res.pop("probs", None)
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    if res["lyrics"]:
        print(pipeline.annotated_lyrics_text(res["lyrics"], res["events"], labels))
        print()
    for ev in res["events"]:
        lab = labels.get(ev["label"], {})
        print(f"{ev['start']:8.2f} {ev['end']:8.2f}  {lab.get('symbol', '?')} {ev['label']:<16} conf={ev.get('confidence', 0):.2f} ({ev['source']})")


def cmd_import_gtsinger(args):
    from .importers.gtsinger import import_gtsinger

    pid = import_gtsinger(args.root, project_id=args.project_id, project_name=args.name, include_extra=args.extra,
                          singers=args.singer, limit=args.limit)
    print(f"project id: {pid}")


def cmd_bench_align(args):
    from functools import partial

    from .lyrics import benchmark
    from .lyrics.align import align_tokens, get_aligner

    aligner = get_aligner(None) if args.stock_aligner else None  # None: the sung aligner when trained
    held = None if args.stock_aligner else benchmark.held_out_songs(args.project)
    clips = benchmark.sample_clips(args.project, args.limit, seed=args.seed, clip_ids=args.clip, songs=held)
    if held is not None:
        print(f"The sung aligner was trained on this project: scoring only its {len(held)} held-out songs.",
              file=sys.stderr)
    if not clips:
        raise SystemExit("No clips with lyrics in that project.")
    align = partial(align_tokens, aligner=aligner, qwen_agree=0.0 if args.no_refine else None,
                    adlibs=not args.no_adlibs)
    result = benchmark.run(clips, align, starts_only=args.word_onsets, log=lambda m: print(m, file=sys.stderr),
                           details=Path(args.details) if args.details else None)
    print(json.dumps(result, ensure_ascii=False, indent=1))


def cmd_train_aligner(args):
    from .lyrics.train_aligner import train

    train(args.project, args.language, epochs=args.epochs, lr=args.lr, freeze_layers=args.freeze_layers,
          test_every=args.test_every, out=Path(args.out) if args.out else None,
          progress=lambda message: print(message, flush=True))


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="utatte")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="start the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8750)
    s.add_argument("--tailnet", action="store_true", help="also listen on the active Tailscale IPv4 address")
    s.add_argument("--no-browser", action="store_true")
    s.set_defaults(fn=cmd_serve)

    a = sub.add_parser("analyze", help="detect techniques in one recording")
    a.add_argument("audio")
    a.add_argument("--lyrics", help="UTF-8 text file with the lyrics")
    a.add_argument("--language", choices=("ja", "en", "zh"), default="ja", help="Lyric language (zh for Mandarin)")
    a.add_argument("--model", help="model id (default: rule detectors only)")
    a.add_argument("--out", help="write the full result JSON here")
    a.add_argument("--workdir")
    a.set_defaults(fn=cmd_analyze)

    g = sub.add_parser("import-gtsinger", help="import a GTSinger folder as a project")
    g.add_argument("root")
    g.add_argument("--project-id")
    g.add_argument("--name", default="GTSinger")
    g.add_argument("--extra", action="store_true", help="also import mixed voice / pharyngeal labels")
    g.add_argument("--singer", action="append", help="only these singer folders (repeatable)")
    g.add_argument("--limit", type=int)
    g.set_defaults(fn=cmd_import_gtsinger)

    b = sub.add_parser("bench-align", help="score lyric alignment against a project's checked lyric times")
    b.add_argument("--project", required=True)
    b.add_argument("--clip", action="append", help="only these clip ids (repeatable)")
    b.add_argument("--limit", type=int, help="random sample of this many clips")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--word-onsets", action="store_true",
                   help="score only each word's first syllable (GTSinger: inner syllable times are interpolated)")
    b.add_argument("--no-refine", action="store_true", help="CTC aligner only, without the Qwen3 onset refinement")
    b.add_argument("--no-adlibs", action="store_true", help="do not look for sung syllables missing from the text")
    b.add_argument("--details", help="write per-clip onset pairs as JSON here")
    b.add_argument("--stock-aligner", action="store_true", help="use the stock MMS model, not the sung fine-tune")
    b.set_defaults(fn=cmd_bench_align)

    ta = sub.add_parser("train-aligner", help="fine-tune the lyric aligner on sung clips with lyrics")
    ta.add_argument("--project", action="append", required=True, help="project id (repeatable)")
    ta.add_argument("--language", choices=("ja", "en", "zh"), default="ja")
    ta.add_argument("--epochs", type=int, default=2)
    ta.add_argument("--lr", type=float, default=3e-5)
    ta.add_argument("--freeze-layers", type=int, default=12, help="lower transformer layers kept as trained on speech")
    ta.add_argument("--test-every", type=int, default=5, help="hold out about one song in N for testing (0: none)")
    ta.add_argument("--out", help="output folder (default: data/aligners/sung-<language>, used automatically)")
    ta.set_defaults(fn=cmd_train_aligner)

    t = sub.add_parser("train", help="train a detector (see utatte train --help)", add_help=False)
    t.set_defaults(fn=None)

    args, rest = ap.parse_known_args(argv)
    if args.cmd == "train":
        from .model.train import main as train_main

        return train_main(rest)
    args.fn(args)


if __name__ == "__main__":
    main()
