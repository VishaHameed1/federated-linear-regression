class LinearModel:

    def __init__(self, w=0.0, b=0.0):
        self.w = w
        self.b = b

    def predict(self, x):
        return self.w * x + self.b