"""connect() retries until the relay echoes the hello (a tunnel may accept and close first)."""

import asyncio

from distributed_ofm.runtime.common import connect, hello, read_frame, write_frame


def test_connect_retries_until_hello_echo():
    async def scenario():
        attempts = []

        async def handle(reader, writer):
            greeting = await read_frame(reader)
            attempts.append(greeting)
            if len(attempts) > 1:  # the first connection is closed, as by a proxy whose target is down
                write_frame(writer, greeting)
                await writer.drain()
                await asyncio.sleep(0.5)
            writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        reader, writer = await connect("127.0.0.1", port, hello("edge", 2), timeout_s=5)
        writer.close()
        server.close()
        return attempts

    attempts = asyncio.run(scenario())
    assert attempts == [hello("edge", 2)] * 2
