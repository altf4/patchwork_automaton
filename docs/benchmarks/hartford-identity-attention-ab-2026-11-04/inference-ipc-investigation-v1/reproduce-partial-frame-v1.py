"""Reproduce inherited multiprocessing pipe corruption after child timeout.

This is a transport-only diagnostic. It loads no policy, engine, training data,
or experiment output, and launches no game. A disposable child consumes exactly
the frame header that Connection.recv() consumes before reading its body. The
parent then terminates that child, as the hard game deadline does, and attempts
to receive on the same inherited endpoint. The remaining pickle body is wrongly
treated as a new frame header by that next receive.

The reproduction establishes a possible mechanism; by itself it does not prove
the complete history or validity of any production game.
"""

from datetime import datetime, timezone
import json
import multiprocessing as mp
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
import platform
import struct
import sys
import time


def consume_header_then_wait(connection, notification):
    header = connection._recv(4).getvalue()
    notification.send({"frame_size": struct.unpack("!i", header)[0]})
    while True:
        time.sleep(1)


def reproduce():
    context = mp.get_context("fork")
    server, shared_client = context.Pipe()
    notification, child_notification = context.Pipe(duplex=False)
    response = (True, {
        "logits": [[0.25, -0.25]], "value": [[0.0]], "memory_out": [[]],
    })
    serialized = bytes(ForkingPickler.dumps(response))
    process = context.Process(target=consume_header_then_wait,
                              args=(shared_client, child_notification))
    process.start()
    child_notification.close()
    try:
        server.send(response)
        if not notification.poll(5):
            raise RuntimeError("Child did not reach the controlled interruption point")
        consumed = notification.recv()
        process.terminate()
        process.join(5)
        if process.is_alive():
            raise RuntimeError("Disposable diagnostic child did not terminate")
        error = None
        try:
            shared_client.recv()
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
        expected = {"type": "EOFError", "message": "Ran out of input"}
        if error != expected:
            raise AssertionError({"expected": expected, "observed": error})
        return {
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
            "passed": True,
            "transport_only": True,
            "production_artifacts_modified": False,
            "games_run": 0,
            "child_consumed": consumed,
            "child_exit_code": process.exitcode,
            "remaining_body_prefix_hex": serialized[:4].hex(),
            "body_prefix_as_signed_frame_size": struct.unpack("!i", serialized[:4])[0],
            "next_receive_error": error,
            "interpretation": (
                "Killing a child after the persistent frame header is consumed "
                "leaves its pickle body on the shared endpoint. The next recv "
                "interprets the pickle prefix as a negative frame length and "
                "passes an empty body to pickle, producing the observed EOFError."
            ),
            "limitation": (
                "Proves the unsafe transport mechanism, not which production "
                "games were affected or whether retained inference replies "
                "always belonged to their intended requests."
            ),
        }
    finally:
        if process.is_alive():
            process.kill()
            process.join(5)
        for connection in (server, shared_client, notification):
            connection.close()


if __name__ == "__main__":
    result = reproduce()
    output = Path(__file__).with_name("reproduce-partial-frame-v1-result.json")
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))
