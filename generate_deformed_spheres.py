import os
import time

import tqdm

from bsa.datasets.sphere_dataset_gen import Sphere

if __name__ == "__main__":
    def create_tube(_file_name):
        sphere = Sphere(radius=1, center=[0,0,0])
        sphere.deform()
        sphere.save("data_spheres", _file_name)
    # create two folders training and testing with 300 bend tubes each with different angles
    if not os.path.exists("data_spheres"):
        os.mkdir("data_spheres")
    if not os.path.exists("data_spheres/training"):
        os.mkdir("data_spheres/training")
    if not os.path.exists("data_spheres/testing"):
        os.mkdir("data_spheres/testing")
    for i in tqdm.trange(0,2, desc="training"):
        file_name = os.path.join("training", f"sphere_{i}")
        create_tube(file_name)
        # make a delay of 0.1 seconds
        time.sleep(0.1)
    # for i in tqdm.trange(0,300, desc='testing'):
    #     random_angle = np.round(180*np.random.rand(), 3)
    #     file_name = os.path.join("testing", f"sphere_{i}_{str(random_angle).replace('.','p')}")
    #     create_tube(random_angle, file_name)
    #     time.sleep(0.1)