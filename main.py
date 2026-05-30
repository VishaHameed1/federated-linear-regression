from clients.client import Client
from server.server import Server
from server.aggregator import fedavg


server = Server()

clients = [
    Client(1),
    Client(2),
    Client(3)
]

ROUNDS = 10


for round_num in range(1, ROUNDS + 1):

    print("\n" + "=" * 50)
    print(f"ROUND {round_num}")
    print("=" * 50)

    print(
        "Global Model:",
        server.global_model
    )

    updates = []

    for client in clients:

        local_model = client.train(
            server.send_model()
        )

        updates.append(local_model)

    new_global = fedavg(updates)

    server.update_model(new_global)

    print(
        "\nUpdated Global Model:",
        server.global_model
    )

print("\nTraining Finished")