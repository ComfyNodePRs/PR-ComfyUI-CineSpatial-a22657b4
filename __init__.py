"""ComfyUI entry point for the CineSpatial worker nodes."""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, runtime_health_report


def _register_health_route() -> None:
    """Expose a cheap authenticated readiness probe through ComfyUI's server."""
    try:
        from aiohttp import web
        from server import PromptServer
    except ImportError:
        return

    async def health(_request):
        return web.json_response(runtime_health_report())

    try:
        PromptServer.instance.routes.get("/cinespatial/health")(health)
    except RuntimeError:
        # ComfyUI development reloads may import the package more than once.
        pass


_register_health_route()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
