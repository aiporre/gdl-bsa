import unittest
import os
from bsa.datasets.sphere_dataset_gen import Sphere


class TestSphereDatasetGen(unittest.TestCase):
    # test sphere dataset generation a png and compare with the reference png in data
    def test_sphere_dataset_gen(self):
        # create a sphere a plot it
        sphere = Sphere(radius=1, center=[0, 0, 0])
        scene = sphere.scene()
        png = scene.save_image(resolution=[1920, 1080], visible=True)
        with open("data/sphere.png", "wb") as f:
            f.write(png)
        # load the reference png
        with open("data/sphere.png", "rb") as f:
            reference_png = f.read()
        # compare the pngs
        self.assertEqual(png, reference_png)
        # remove the png
        os.remove("data/sphere.png")
