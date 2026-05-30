def fedavg(client_models):

    total_w = 0
    total_b = 0

    num_clients = len(client_models)

    for model in client_models:

        total_w += model["w"]
        total_b += model["b"]

    return {
        "w": total_w / num_clients,
        "b": total_b / num_clients
    }