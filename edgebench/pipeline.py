"""Three stage pipelining (preprocess, inference, postprocess) with worker threads.

OpenCV and ONNX Runtime release the Python GIL while they work, so the stages genuinely overlap.
The same idea on a GPU uses CUDA streams, see cuda/ and docs/EDGE_THEORY.md.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable, Iterable, List, Tuple


def run_sequential(items: Iterable[Any], pre: Callable, infer: Callable, post: Callable) -> Tuple[List[Any], float]:
    t0 = time.perf_counter()
    out = [post(infer(pre(x))) for x in items]
    return out, time.perf_counter() - t0


def run_pipelined(items: Iterable[Any], pre: Callable, infer: Callable, post: Callable, depth: int = 2) -> Tuple[List[Any], float]:
    q1: "queue.Queue" = queue.Queue(maxsize=depth)
    q2: "queue.Queue" = queue.Queue(maxsize=depth)
    q_mid: "queue.Queue" = queue.Queue(maxsize=depth)
    q3: "queue.Queue" = queue.Queue()
    END = object()
    errors: List[BaseException] = []

    def stage(fn: Callable, qin: "queue.Queue", qout: "queue.Queue") -> None:
        try:
            while True:
                x = qin.get()
                if x is END:
                    break
                qout.put(fn(x))
        except BaseException as e:  # pragma: no cover
            errors.append(e)
        finally:
            qout.put(END)

    def feed() -> None:
        for x in items:
            q1.put(x)
        q1.put(END)

    t0 = time.perf_counter()
    threads = [
        threading.Thread(target=feed, daemon=True),
        threading.Thread(target=stage, args=(pre, q1, q2), daemon=True),
        threading.Thread(target=stage, args=(infer, q2, q_mid), daemon=True),
        threading.Thread(target=stage, args=(post, q_mid, q3), daemon=True),
    ]
    for t in threads:
        t.start()
    out: List[Any] = []
    while True:
        r = q3.get()
        if r is END:
            break
        out.append(r)
    for t in threads:
        t.join(timeout=5)
    if errors:
        raise errors[0]
    return out, time.perf_counter() - t0
