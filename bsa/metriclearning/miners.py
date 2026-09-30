class DataMiner:
    def __init__(self, iteration_steps, **kwargs):
        self.iteration_steps = iteration_steps
        self.kwargs = kwargs

    def __len__(self):
        pass

    def __iter__(self):
        for _ in range(self.iteration_steps):
            yield self.get_batch()

    def get_batch(self):
        pass
