Excellent. **Project 2 is where Federated Learning becomes real ML.**

Instead of fake weights, clients will train a simple **Linear Regression** model on their local data and send learned parameters to the server.

---

# Mini Project 2: Federated Linear Regression

## Learning Goals

By the end, you'll understand:

✅ Local training

✅ Model parameters

✅ FedAvg

✅ Communication rounds

✅ Global model updates

✅ Real Federated Learning workflow

---

# Architecture

```text
                SERVER
                   │
         Global Model (w,b)
                   │
      ┌────────────┼────────────┐
      │            │            │
      ▼            ▼            ▼

   Client 1     Client 2     Client 3

Train on      Train on      Train on
Local Data    Local Data    Local Data

      ▲            ▲            ▲
      └────────────┼────────────┘
                   │
           FedAvg Aggregation
                   │
            New Global Model
```

---

# Project Structure

```text
federated-linear-regression/

│
├── clients/
│   └── client.py
│
├── server/
│   ├── server.py
│   └── aggregator.py
│
├── data/
│   └── datasets.py
│
├── models/
│   └── linear_model.py
│
├── main.py
│
└── README.md
```

---

# Folder: models

## models/linear_model.py

A simple linear model:

[
y = wx + b
]

genui{"math_block_widget_always_prefetch_v2":{"content":"y=wx+b"}}

```python
class LinearModel:

    def __init__(self, w=0.0, b=0.0):
        self.w = w
        self.b = b

    def predict(self, x):
        return self.w * x + self.b
```

---

# Folder: data

## data/datasets.py

Different clients own different data.

```python
client_data = {

    1: {
        "x": [1, 2],
        "y": [2, 4]
    },

    2: {
        "x": [3, 4],
        "y": [6, 8]
    },

    3: {
        "x": [5, 6],
        "y": [10, 12]
    }

}
```

Notice:

```text
y = 2x
```

---

# Folder: clients

## clients/client.py

```python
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
```
This code snippet defines a 
train
 method for a 
Client
 class.

The method takes in a global_model parameter, which is a dictionary containing the values of w and b for the global model.

Inside the method, it retrieves the local data (x and y) for the client from the client_data dictionary using the client's ID.

Then, it initializes the learning rate (lr) to 0.01.

The method then enters a loop that iterates 100 times. In each iteration, it calculates the gradient (dw and db) for the global model's parameters (w and b) based on the local data.

After calculating the gradients, it updates the values of w and b using the gradient descent algorithm.

Finally, it prints the updated values of w and b for the client and returns a dictionary containing the updated values of w and b.


---

# Folder: server

## server/server.py

```python
class Server:

    def __init__(self):

        self.global_model = {
            "w": 0.0,
            "b": 0.0
        }

    def send_model(self):
        return self.global_model

    def update_model(self, new_model):
        self.global_model = new_model
```

---

# Folder: server

## server/aggregator.py

FedAvg:

```python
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
```

---

# Main Program

## main.py

```python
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
```

---

# Expected Learning Outcome

After several rounds, the global model should approach:

```text
w ≈ 2
b ≈ 0
```

because the hidden relationship is:

```text
y = 2x
```

---

# How This Maps to Real Federated Learning

| This Project      | Real FL                 |
| ----------------- | ----------------------- |
| Linear Regression | Neural Network          |
| w, b              | Millions of weights     |
| 3 clients         | Thousands of devices    |
| Lists             | Real datasets           |
| FedAvg            | FedAvg/FedProx/SCAFFOLD |
| Python loops      | PyTorch training        |

---

## References (Foundational Reading)

* Communication-Efficient Learning of Deep Networks from Decentralized Data — Introduced the FedAvg algorithm used in modern Federated Learning.
* Machine Learning — Linear regression and gradient descent are core ML concepts.
* Gradient Descent — Used locally by each client to learn model parameters.

Once you're comfortable with this project, the next natural step is **Project 3: Federated MNIST using PyTorch**, where you'll train an actual neural network and experience the same workflow used in many FL tutorials and research prototypes.


Output:
PS C:\Users\as\Documents\federated-linear-regression> python main.py

==================================================
ROUND 1
==================================================
Global Model: {'w': 0.0, 'b': 0.0}
Client 1: w=1.521, b=0.772
Client 2: w=1.86, b=0.501
Client 3: w=1.938, b=0.344

Updated Global Model: {'w': 1.7728649088458788, 'b': 0.5390254847278361}

==================================================
ROUND 2
==================================================
Global Model: {'w': 1.7728649088458788, 'b': 0.5390254847278361}
Client 1: w=1.738, b=0.425
Client 2: w=1.849, b=0.538
Client 3: w=1.9, b=0.553

Updated Global Model: {'w': 1.8289305885901654, 'b': 0.5053921709801991}

==================================================
ROUND 3
==================================================
Global Model: {'w': 1.8289305885901654, 'b': 0.5053921709801991}
Client 1: w=1.764, b=0.382
Client 2: w=1.861, b=0.494
Client 3: w=1.908, b=0.511

Updated Global Model: {'w': 1.8443624368527447, 'b': 0.4625666967149485}

==================================================
ROUND 4
==================================================
Global Model: {'w': 1.8443624368527447, 'b': 0.4625666967149485}
Client 1: w=1.784, b=0.349
Client 2: w=1.873, b=0.452
Client 3: w=1.916, b=0.468

Updated Global Model: {'w': 1.8576570049959067, 'b': 0.42311788721180993}

==================================================
ROUND 5
==================================================
Global Model: {'w': 1.8576570049959067, 'b': 0.42311788721180993}
Client 1: w=1.803, b=0.32
Client 2: w=1.884, b=0.414
Client 3: w=1.923, b=0.428

Updated Global Model: {'w': 1.8697987933016158, 'b': 0.3870275950416624}

==================================================
ROUND 6
==================================================
Global Model: {'w': 1.8697987933016158, 'b': 0.3870275950416624}
Client 1: w=1.819, b=0.292
Client 2: w=1.894, b=0.378
Client 3: w=1.929, b=0.391

Updated Global Model: {'w': 1.8809045000139026, 'b': 0.35401553069991903}

==================================================
ROUND 7
==================================================
Global Model: {'w': 1.8809045000139026, 'b': 0.35401553069991903}
Client 1: w=1.835, b=0.267
Client 2: w=1.903, b=0.346
Client 3: w=1.935, b=0.358

Updated Global Model: {'w': 1.8910629198589533, 'b': 0.3238192738986217}

==================================================
ROUND 8
==================================================
Global Model: {'w': 1.8910629198589533, 'b': 0.3238192738986217}
Client 1: w=1.849, b=0.245
Client 2: w=1.911, b=0.317
Client 3: w=1.941, b=0.327

Updated Global Model: {'w': 1.9003548626473394, 'b': 0.29619864958007364}

==================================================
ROUND 9
==================================================
Global Model: {'w': 1.9003548626473394, 'b': 0.29619864958007364}
Client 1: w=1.862, b=0.224
Client 2: w=1.919, b=0.29
Client 3: w=1.946, b=0.299

Updated Global Model: {'w': 1.9088542359893543, 'b': 0.27093396559221467}

==================================================
ROUND 10
==================================================
Global Model: {'w': 1.9088542359893543, 'b': 0.27093396559221467}
Client 1: w=1.874, b=0.205
Client 2: w=1.926, b=0.265
Client 3: w=1.951, b=0.274

Updated Global Model: {'w': 1.916628643225276, 'b': 0.24782426866422433}

Training Finished