#!/usr/bin/env python3
"""Regression test: timed-out children are terminated and killed."""

import multiprocessing as mp
import signal
import time

from run_extraction import wait_for_child


def spin_forever(ready):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.send(True)
    ready.close()
    while True:
        pass


def main():
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=spin_forever, args=(child,))
    process.start()
    child.close()
    assert parent.poll(5)
    assert parent.recv() is True
    parent.close()
    started = time.time()
    try:
        wait_for_child(
            process, 0.05, "synthetic-spinner",
            terminate_timeout=0.05, kill_timeout=1)
    except RuntimeError as error:
        assert "synthetic-spinner exceeded orchestration timeout" in str(error)
    else:
        raise AssertionError("timeout helper accepted a spinning child")
    assert not process.is_alive()
    assert process.exitcode is not None
    assert time.time() - started < 3


if __name__ == "__main__":
    main()
