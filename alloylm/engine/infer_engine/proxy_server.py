import asyncio
import importlib.util
import json
import os
import signal
import traceback

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel as PydanticBaseModel

from alloylm.engine.infer_engine.utils import session_id_from_api_key
from alloylm.server.client import SharedSession
from alloylm.utils import get_free_port
from alloylm.engine.train_engine.utils import get_engine_logger as get_logger

# method


def report_error_once(message: str):
    if not hasattr(report_error_once, "_collected_error"):
        report_error_once._collected_error = set()
    _collected_error = report_error_once._collected_error

    if message not in _collected_error:
        get_logger().critical(message)
        _collected_error.add(message)


async def simple_forward_request(request_content: dict, url):
    # The proxy forwards thousands of requests an hour; the process-wide session
    # keeps the keep-alive connections to the engines instead of opening (and
    # leaving in TIME_WAIT) one TCP connection per forwarded request.
    session = await SharedSession.get_session()
    async with session.post(url, json=request_content, timeout=7200) as response:
        assert response.status == 200, f"Request failed with status {response.status}, {await response.text()}"
        text = await response.text()
        try:
            return json.loads(text)
        except Exception:  # noqa
            return text


async def streaming_forward_request(request_content: dict, url, on_done=None):
    """Forward one streaming response, closing the upstream when the stream
    ends."""
    session = await SharedSession.get_session()
    response = None
    try:
        response = await session.post(url, json=request_content, timeout=7200)
        if response.status != 200:
            detail = await response.text()
            raise HTTPException(status_code=response.status, detail=detail)
    except BaseException:
        if response is not None:
            response.release()
        if on_done is not None:
            on_done()
        raise

    async def body():
        try:
            async for chunk in response.content.iter_any():
                yield chunk
        finally:
            # The session outlives the response: only the response is released here.
            response.release()
            if on_done is not None:
                on_done()

    return StreamingResponse(
        body(),
        status_code=response.status,
        media_type=response.headers.get("content-type"),
    )


PROXY_METHOD_MAPPING = {"default": simple_forward_request}


# for server add
class ServerAddInfo(PydanticBaseModel):
    models: list[str]
    role: int | None = 0


class ServerAddRequest(PydanticBaseModel):
    url: str
    status: ServerAddInfo


# for  scheduler


class ProxyServer:
    def __init__(self, port, ip="0.0.0.0", method="default"):
        self.port = port
        self.ip = ip if ip is not None else os.popen("hostname -I").read().strip().split()[0]
        self.servers = {}

        self.server = None
        self.task = None
        self.method_name = method
        if method.endswith(".py"):
            spec = importlib.util.spec_from_file_location("custom_method", os.path.abspath(method))
            custom_method = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(custom_method)
            self.method = custom_method.method
        else:
            self.method = PROXY_METHOD_MAPPING[method]

        self.logger = get_logger()

    def get_ip(self):
        return self.ip

    def resolve_session_id(self, request, request_content) -> int | None:
        """Session this request belongs to: the one in the body, or the one the auth
        token stands for. None means "not a session", i.e. any server will do.

        The derived id is written back into the body so the backend serves the same
        session (and keeps its KV cache) instead of inventing a new one.
        """
        session_id = request_content.get("session_id", -1)
        if session_id is None or session_id == -1:
            session_id = session_id_from_api_key(request)
            if session_id is None:
                return None
            request_content["session_id"] = session_id
        return session_id

    # route schedule

    def acquire_server_url(self, model):
        servers = self.servers.get(model, None)
        if servers:
            servers = list(servers.items())
            servers.sort(key=lambda x: x[1])  # Sort by running count
            server_url = servers[0][0]  # Get the server with the least
            self.servers[model][server_url] += 1  # Increment running count
            return server_url
        else:
            return None

    def release_server_url(self, model, url):
        if model in self.servers and url in self.servers[model]:
            self.servers[model][url] -= 1  # Decrement running count

    def take_server(self, request_content):
        """Reserve the least-busy server for this request's model."""
        model_name = request_content.get("model", self.servers.keys().__iter__().__next__())
        server_url = self.acquire_server_url(model_name)
        if server_url is None:
            raise HTTPException(
                status_code=500,
                detail=f"No available server for the requested model: {model_name}",
            )
        return model_name, server_url

    # execute

    # apis
    async def launch(self):
        app = FastAPI(title="OpenAI-compatible API")

        app.post("/v1/chat/completions")(self.chat_completion)
        app.post("/v1/chat/interactive")(self.chat_interactive_v1)
        app.post("/generate")(self.generate)
        app.post("/abort_request")(self.abort_request)
        app.post("/nodes/add")(self.add)
        app.post("/nodes/remove")(self.remove)
        app.get("/v1/models")(self.models)

        config = uvicorn.Config(app, host=self.ip, port=self.port, log_level="error", timeout_keep_alive=3600)
        server = uvicorn.Server(config)
        loop = asyncio.get_event_loop()
        task = loop.create_task(server.serve())

        # Wait for server to start
        while not server.started:
            await asyncio.sleep(0.01)

        self.task = task
        self.server = server

        loop = asyncio.get_running_loop()
        try:
            loop.add_signal_handler(signal.SIGTERM, lambda: asyncio.create_task(self.force_stop(signal.SIGTERM)))
            loop.add_signal_handler(signal.SIGINT, lambda: asyncio.create_task(self.force_stop(signal.SIGINT)))
        except Exception as e:  # noqa
            self.logger.warning(f"Failed to set signal handlers: {e}")
        self.logger.info(f"Launched Proxy Server running on {self.ip}:{self.port} with {self.method_name} method")

    async def chat_completion(self, request: Request):
        if not hasattr(self, "interactive_sessions"):
            self.interactive_sessions = {}
        request_content = await request.json()
        session_id = self.resolve_session_id(request, request_content)
        if session_id is not None:
            if session_id not in self.interactive_sessions:
                model_name, server_url = self.take_server(request_content)
                self.interactive_sessions[session_id] = (model_name, server_url)
            model_name, server_url = self.interactive_sessions[session_id]
        else:
            server_url = None
            model_name = None

        stream = request_content.get("stream") is True
        if stream:
            manage_url = server_url is None
            if manage_url:
                model_name, server_url = self.take_server(request_content)
            release_session = session_id is not None and len(request_content.get("messages", [])) == 0

            def release():
                if manage_url or release_session:
                    self.release_server_url(model_name, server_url)
                if release_session:
                    self.interactive_sessions.pop(session_id, None)

            return await streaming_forward_request(request_content, server_url + "/v1/chat/completions", release)
        try:
            return await self.transmit(request, post_url="v1/chat/completions", server_url=server_url)
        finally:
            if server_url is not None and len(request_content["messages"]) == 0:
                self.release_server_url(model_name, server_url)
                self.interactive_sessions.pop(session_id, None)

    async def chat_interactive_v1(self, request: Request):
        if not hasattr(self, "interactive_sessions"):
            self.interactive_sessions = {}
        request_content = await request.json()
        session_id = self.resolve_session_id(request, request_content)
        if session_id in self.interactive_sessions:
            model_name, server_url = self.interactive_sessions[session_id]
            if request_content.get("interactive_mode", False) is False:  # release session
                self.interactive_sessions.pop(session_id)
                self.release_server_url(model_name, server_url)
        elif request_content.get("interactive_mode", False) is True:
            model_name, server_url = self.take_server(request_content)
            self.interactive_sessions[session_id] = (model_name, server_url)
        else:
            server_url = None  # not in interactive mode, normal acquire

        return await self.transmit(request, post_url="v1/chat/interactive", server_url=server_url)

    async def generate(self, request: Request):
        if not hasattr(self, "interactive_sessions"):
            self.interactive_sessions = {}
        request_content = await request.json()
        session_id = self.resolve_session_id(request, request_content)
        if session_id is not None:
            if session_id in self.interactive_sessions:
                model_name, server_url = self.interactive_sessions[session_id]
            else:
                model_name, server_url = self.take_server(request_content)
                self.interactive_sessions[session_id] = (model_name, server_url)
        else:
            server_url = None  # not in interactive mode, normal acquire

        return await self.transmit(request, post_url="generate", server_url=server_url)

    async def abort_request(self, request: Request):
        all_urls = {url for servers in self.servers.values() for url in servers}
        futures = [
            asyncio.create_task(self.transmit(request, post_url="abort_request", server_url=url)) for url in all_urls
        ]
        results = await asyncio.gather(*futures, return_exceptions=True)
        return results[0]

    async def transmit(self, request: Request, post_url, server_url=None, request_content=None):
        if request_content is None:
            request_content = await request.json()

        manage_url = server_url is None
        model_name = None
        try:
            if manage_url:
                model_name, server_url = self.take_server(request_content)

            # Create task and wait with disconnect check
            return await self.method(request_content, server_url + "/" + post_url)
        except HTTPException:
            raise
        except Exception as e:  # noqa
            report_error_once(f"Error in transmit: {e}\n{traceback.format_exc()}")
            raise HTTPException(status_code=500, detail=f"Error in transmit: {e}\n{traceback.format_exc()}")
        finally:
            if manage_url and model_name and server_url:
                self.release_server_url(model_name, server_url)

    async def add(self, request: ServerAddRequest):
        for model in request.status.models:
            if model not in self.servers:
                self.servers[model] = {}
            if request.url not in self.servers[model]:
                self.servers[model][request.url] = 0
        self.logger.info(f"Added server {request.url} for models {request.status.models}")
        return {"status": "added"}

    async def remove(self, request: ServerAddRequest):
        exist = False
        for model in request.status.models:
            if model in self.servers and request.url in self.servers[model]:
                self.servers[model].pop(request.url)
                exist = True
        if not exist:
            self.logger.info("No such server to remove.")
            return {"status": "not exist"}
        else:
            self.logger.info(f"Remove server {request.url} for models {request.status.models}")
            return {"status": "removed"}

    async def models(self):
        return {"data": [{"id": model, "object": "model"} for model in self.servers]}

    # stop server

    async def stop_server(self):
        if self.task is not None:
            self.server.should_exit = True
            await self.task
            self.task = None
            self.server = None
            # The session is the process's, not this server's: another user of it may
            # still be in flight, so stopping the proxy does not close it.
            self.logger.info(f"Proxy server on {self.port} stopped successfully")

    async def wait_closed(self):
        if self.task is not None:
            await self.task
            self.task = None
            self.server = None
        else:
            print("Server is not running, nothing to wait for.")

    async def force_stop(self, signum):
        """Force stop the server."""
        print(f"Received signal {signum}, stopping server...")
        await self.stop_server()
        print("Server stopped.")


class _RayProxyActor:
    """The body of the Ray actor: one ProxyServer, started on the loop the actor owns.

    Defined outside Ray's decorator so importing this module never needs ray; the
    actor class is built in `RayProxyServer.launch`.
    """

    def __init__(self, port, ip, method):
        self.proxy = ProxyServer(port, ip, method)

    async def start(self):
        if not self.proxy.port:
            self.proxy.port = get_free_port()
        await self.proxy.launch()
        # Bind on 0.0.0.0 but tell the caller where it really is: the engines reach the
        # proxy across the cluster, and 0.0.0.0 is not an address they can dial.
        import ray

        return ray.util.get_node_ip_address(), self.proxy.port

    async def stop(self):
        await self.proxy.stop_server()

    async def wait(self):
        await self.proxy.wait_closed()


class RayProxyServer(ProxyServer):
    """A ProxyServer whose HTTP front runs inside a Ray actor.

    The proxy then lives on a node of the cluster instead of in the driver, which is
    what an engine started as a Ray actor elsewhere needs: its `/nodes/add` call has to
    reach an address the whole cluster can dial, and the driver's port is often on
    another machine or behind a different network.

        proxy = RayProxyServer(port=0, method="default")
        await proxy.launch()                 # actor started; self.ip / self.port filled
        engines POST to http://{proxy.get_ip()}:{proxy.port}/nodes/add
        await proxy.stop_server()

    `port=0` asks the actor to pick a free port on its own node. Everything else --
    routes, server pool, request forwarding -- is ProxyServer's, unchanged.
    """

    def __init__(self, port=0, ip="0.0.0.0", method="default", *, num_cpus=1, name=None, pin_to_head=False):
        super().__init__(port, ip, method)
        self.num_cpus = num_cpus
        self.name = name
        self.pin_to_head = pin_to_head
        self.actor = None

    async def launch(self):
        import ray  # local: the module must import on machines that never run ray

        if not ray.is_initialized():
            raise RuntimeError("RayProxyServer needs a running Ray cluster: call ray.init() first")
        actor_class = ray.remote(num_cpus=self.num_cpus)(_RayProxyActor)
        options = {"name": self.name} if self.name is not None else {}
        if self.pin_to_head:
            # The caller was handed this address (MASTER_ADDR:port) before the actor started, so
            # the actor has to run where that address is: the head node, not wherever Ray likes.
            options["resources"] = {"node:__internal_head__": 0.0001}
        self.actor = actor_class.options(**options).remote(self.port, self.ip, self.method_name)
        ip, port = await self.actor.start.remote()
        self.ip, self.port = ip, port
        self.logger.info(f"Launched Ray proxy server on {self.ip}:{self.port}")
        return self

    def get_ip(self):
        return self.ip

    async def stop_server(self):
        if self.actor is None:
            return
        actor, self.actor = self.actor, None
        try:
            await actor.stop.remote()
        finally:
            import ray

            ray.kill(actor)
        self.logger.info(f"Ray proxy server on {self.port} stopped")

    async def wait_closed(self):
        if self.actor is not None:
            await self.actor.wait.remote()


def proxy_server_for(port, ip="0.0.0.0", method="default"):
    """The proxy this rank should run: a Ray one when a cluster is already up.

    Ranks other than 0 are told `http://MASTER_ADDR:port` before any proxy has started,
    so with Ray the proxy is pinned to the head node (where that address lives); without
    a cluster -- or without ray installed -- a plain in-process server answers instead.
    """
    try:
        import ray
    except ImportError:
        return ProxyServer(port, ip, method)
    if not ray.is_initialized():
        return ProxyServer(port, ip, method)
    return RayProxyServer(port, ip, method, pin_to_head=True)
