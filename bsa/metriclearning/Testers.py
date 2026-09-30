import torch
from pytorch_metric_learning.testers import BaseTester


def to_dtype(x, tensor=None, dtype=None):
    if not torch.is_autocast_enabled():
        dt = dtype if dtype is not None else tensor.dtype
        if x.dtype != dt:
            x = x.type(dt)
    return x


class FaustTester(BaseTester):
    def __init__(self, get_embeddings=False, *args, **kwargs):
        super(FaustTester, self).__init__(*args, **kwargs)
        self.get_embeddings = get_embeddings

    def get_embeddings_for_eval(self, trunk_model, embedder_model, input_imgs):
        def _to_device(x, tensor=None, device=None, dtype=None):
            dv = device if device is not None else tensor.device
            if x.device != dv:
                x = x.to(dv)
            if dtype is not None:
                x = to_dtype(x, dtype=dtype)
            return x

        signal, bc = input_imgs
        signal = _to_device(
            signal, device=self.data_device, dtype=self.dtype
        )
        bc = _to_device(
            bc, device=self.data_device, dtype=self.dtype
        )
        input_imgs = (signal, bc)
        # TODO: use the get_embeddings flag to return embeddings from trunk model
        trunk_output = trunk_model(input_imgs)
        if self.get_embeddings:
            # the model should implement a read_hook method to get the embeddings
            trunk_output = trunk_model.embeddings
        if self.use_trunk_output:
            return trunk_output
        return embedder_model(trunk_output)


class TGTester(BaseTester):

    def __init__(self, get_dataloader_fcn, get_embeddings=False, *args, **kwargs):
        super(TGTester, self).__init__(*args, **kwargs)
        self.get_dataloader_fcn = get_dataloader_fcn
        self.get_embeddings = get_embeddings# flag to get embeddings from trunk model

    def get_embeddings_for_eval(self, trunk_model, embedder_model, input_imgs):
        def _to_device(x, x_device, tensor=None, device=None, dtype=None):
            dv = device if device is not None else tensor.device
            if x_device != dv:
                x = x.to(dv)
            if dtype is not None:
                x = to_dtype(x, dtype=dtype)
            return x

        signal, bc = input_imgs
        _signal_device = None
        # if signal has x=none then we take from pos, if that i none too then we set to none
        # interllay BaseTester will handle the none case by taking cpu or gpu depending on availability
        if signal.x is None:
            _signal_device = signal.pos.device if signal.pos is not None else None
        else:
            _signal_device = signal.x.device
        signal = _to_device(
            signal, _signal_device, device=self.data_device, dtype=self.dtype
        )
        # trunk_output = trunk_model(signal, get_embeddings=self.get_embeddings)
        trunk_output = trunk_model(signal)
        if self.get_embeddings:
            # the model should implement a read_hook method to get the embeddings
            trunk_output = trunk_model.embeddings
        if self.use_trunk_output:
            return trunk_output
        return embedder_model(trunk_output)

    def get_all_embeddings(
            self,
            dataset,
            trunk_model,
            embedder_model=None,
            collate_fn=None,
            eval=True,
            return_as_numpy=False,
    ):
        if embedder_model is None:
            embedder_model = torch.nn.Identity()
        if eval:
            trunk_model.eval()
            embedder_model.eval()
        dataloader = self.get_dataloader_fcn(
            dataset, self.batch_size, self.dataloader_num_workers
        )

        embeddings, labels = self.compute_all_embeddings(
            dataloader, trunk_model, embedder_model
        )
        embeddings = self.maybe_normalize(embeddings)
        if return_as_numpy:
            return embeddings.cpu().numpy(), labels.cpu().numpy()
        return embeddings, labels

class ImageTester(BaseTester):

    def __init__(self, get_dataloader_fcn, get_embeddings=False, *args, **kwargs):
        super(ImageTester, self).__init__(*args, **kwargs)
        self.get_dataloader_fcn = get_dataloader_fcn
        self.get_embeddings = get_embeddings# flag to get embeddings from trunk model

    def get_embeddings_for_eval(self, trunk_model, embedder_model, input_imgs):
        def _to_device(x, x_device, tensor=None, device=None, dtype=None):
            dv = device if device is not None else tensor.device
            if x_device != dv:
                x = x.to(dv)
            if dtype is not None:
                x = to_dtype(x, dtype=dtype)
            return x

        signal = input_imgs
        _signal_device = signal.device
        signal = _to_device(
            signal, _signal_device, device=self.data_device, dtype=self.dtype
        )
        # trunk_output = trunk_model(signal, get_embeddings=self.get_embeddings)
        trunk_output = trunk_model(signal)
        if self.get_embeddings:
            # the model should implement a read_hook method to get the embeddings
            trunk_output = trunk_model.embeddings
        if self.use_trunk_output:
            return trunk_output
        return embedder_model(trunk_output)
