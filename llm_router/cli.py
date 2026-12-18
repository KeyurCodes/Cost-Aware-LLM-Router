"""Command line:

    llm-router demo                                   offline demo with simulated models
    llm-router ask "Summarize ..." [--task code]      route one prompt
    llm-router serve --port 8080                      OpenAI-compatible gateway
    llm-router spend --by task                        spend report from the ledger
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import RouterConfig
from .ledger import Ledger


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="llm-router")
    p.add_argument("-c", "--config", default="router.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Run the offline demo")
    a = sub.add_parser("ask", help="Route a single prompt")
    a.add_argument("prompt")
    a.add_argument("--task")
    a.add_argument("--min-confidence", type=float)
    s = sub.add_parser("serve", help="Run the OpenAI-compatible gateway")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    sp = sub.add_parser("spend", help="Show spend from the ledger")
    sp.add_argument("--by", default="model", choices=["model", "task", "outcome"])
    args = p.parse_args(argv)

    if args.cmd == "demo":
        from .demo import run

        run()
        return 0

    cfg = RouterConfig.load(args.config)
    if args.cmd == "spend":
        print(json.dumps(Ledger(cfg.ledger).spend(args.by), indent=2))
        return 0

    from .router import AllModelsFailed, Router

    router = Router(cfg)
    if args.cmd == "ask":
        try:
            r = router.route([{"role": "user", "content": args.prompt}], task=args.task, min_confidence=args.min_confidence)
        except AllModelsFailed as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(r.text)
        print(f"\n[task={r.task} model={r.model} confidence={r.confidence:.2f} cost=${r.cost_usd:.6f} "
              f"attempts={' → '.join(f'{x.model}:{x.outcome}' for x in r.attempts)}]", file=sys.stderr)
        return 0
    if args.cmd == "serve":
        from .server import serve

        httpd = serve(router, args.host, args.port)
        print(f"llm-router listening on http://{args.host}:{args.port}/v1", file=sys.stderr)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
