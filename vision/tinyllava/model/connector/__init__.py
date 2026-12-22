CONNECTOR_FACTORY = {}


def register_connector(name):

    def register(cls):
        if name in CONNECTOR_FACTORY:
            raise ValueError(name)
        CONNECTOR_FACTORY[name] = cls
        return cls

    return register


def ConnectorFactory(connector_name):
    name = {"mlp2x_gelu": "mlp"}.get(connector_name, connector_name)
    if name not in {"mlp", "light_qformer", "encore"}:
        raise ValueError(name)
    return CONNECTOR_FACTORY[name]


from . import mlp, light_qformer, encore
