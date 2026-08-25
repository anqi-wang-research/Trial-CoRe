try:
    from trialcore.graph import build_graph, build_workflow_graph
    __all__ = ["build_graph", "build_workflow_graph"]
except ImportError:
    __all__ = []
