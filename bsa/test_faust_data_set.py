import unittest
from bsa.datasets.faust_data_set import faust_generator_images, FaustImagesDataset


class TestFaustDataSet(unittest.TestCase):
    def test_img_generator(self):
        path_to_image = "/path/to/data/faust/MPI-FAUST/training/scans"
        set_type = 1
        device = None
        for x, y in faust_generator_images(path_to_image, set_type=set_type, device=device):
            print(x.shape)
            print('y:', y)
            break
        print('Test passed!')

    def test_faust_image_dataset(self):
        path_to_image = "/path/to/data/faust/MPI-FAUST/training/scans"
        set_type = 1
        device = None
        dataset = FaustImagesDataset(path_to_image, set_type=set_type, device=device)
        for x, y in dataset:
            print(x.shape)
            print('y:', y)
            break
        print('Test passed!')
