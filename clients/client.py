from data.datasets import client_data


class Client:

    def __init__(self, client_id):
        self.client_id = client_id

    def train(self, global_model):

        x = client_data[self.client_id]["x"]
        y = client_data[self.client_id]["y"]

        w = global_model["w"]
        b = global_model["b"]

        lr = 0.01

        for _ in range(100):

            dw = 0
            db = 0

            n = len(x)

            for xi, yi in zip(x, y):

                pred = w * xi + b

                dw += (pred - yi) * xi
                db += (pred - yi)

            dw = (2 / n) * dw
            db = (2 / n) * db

            w -= lr * dw
            b -= lr * db

        print(
            f"Client {self.client_id}: "
            f"w={round(w,3)}, b={round(b,3)}"
        )

        return {
            "w": w,
            "b": b
        }