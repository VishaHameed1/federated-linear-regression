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