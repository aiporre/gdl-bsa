import random
import time

import numpy as np
import trimesh
import os
import tqdm


class BaseShape:
    def __init__(self, *args, **kwargs):
        pass

    def _create_shape(self):
        print("implement this method in the child class")
        pass

    def scene(self):
        print("implement this method in the child class")
        pass

    def save(self):
        print("implement this method in the child class")
        pass


class Sphere(BaseShape):
    """ class that contains a sphere and its properties
    Parameters:
        radius: float
            radius of the sphere
        center: list[float]
            center of the sphere
    """

    # def __init__(self, radius: float, center: list[float]):
    def __init__(self, radius: float, center: list):
        self.radius = radius
        self.center = center
        self.sphere = self._create_sphere()

    def _create_sphere(self) -> trimesh.Trimesh:
        """ creates a sphere
        Returns:
            sphere: trimesh.Trimesh
                sphere mesh
        """
        sphere = trimesh.creation.icosphere(subdivisions=4, radius=self.radius)
        self.sphere = sphere
        return sphere

    def scene(self):
        """ creates a scene with the sphere
        Returns:
            scene: trimesh.Scene
                scene with the sphere
        """
        scene = trimesh.Scene(self.sphere)
        return scene

    def save(self, root_dir: str, file_name: str = "sphere"):
        """ saves the sphere as a .mesh file
        Parameters:
            root_dir: str
                path to save the sphere
        """
        filepath = os.path.join(root_dir, f"{file_name}.obj")
        self.sphere.export(filepath)

    def deform(self, iterations=10):
        # apply a skew transformation to the sphere with a random number
        for i in range(iterations):
            angle = (random.random() - 0.5) * 4 * np.pi
            direct = np.random.random(3) - 0.5
            point = np.random.random(3) - 0.5
            normal = np.cross(direct, np.random.random(3))
            S = trimesh.transformations.shear_matrix(angle, direct, point, normal)
            self.sphere.apply_transform(S)


class Cylinder(BaseShape):
    def __init__(self, radius: float, height: float, layers: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.radius = radius
        self.height = height
        self.layers = layers
        self.shape = self._create_cylinder()

    def _create_cylinder(self) -> trimesh.Trimesh:
        """ creates a cylinder
        Returns:
            cylinder: trimesh.Trimesh
                cylinder mesh
        """
        cylinders = []
        for i in range(self.layers):
            cylinder = trimesh.creation.cylinder(radius=self.radius, height=self.height / self.layers)
            cylinder.apply_translation([0, 0, i * self.height / self.layers])
            cylinders.append(cylinder)
        cylinder = trimesh.boolean.union(cylinders)
        cylinder.apply_translation([0, 0, -self.height / 2])

        return cylinder

    def scene(self):
        scene = trimesh.Scene(self.bend_tube)
        return scene

    def save(self, root_dir: str):
        filepath = os.path.join(root_dir, "cylinder.obj")
        self.bend_tube.export(filepath)


class BendTube(BaseShape):
    def __init__(self, radius: float, center: list, height: float = 1.0, bend_angle: float = 0.0):
        self.radius = radius
        self.center = center
        self.height = height
        # convert the angle to radians and invert it to make it clockwise
        self.bend_angle = -bend_angle * float(np.pi) / 180
        self._blender_transformation = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
        self.bend_tube = self._create_bend_tube()
        # create a blender transformation matrix 4x4

    def _create_bend_tube(self) -> trimesh.Trimesh:
        """ creates a bend tube
        Returns:
            bend_tube: trimesh.Trimesh
                bend tube mesh
        """
        r0 = self.radius + self.radius / 2
        # create a cylinder
        base_tube = Cylinder(radius=self.radius / 2, height=self.height, layers=100).shape
        # attach a sphere on top of the cylinder
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=self.radius / 2)
        sphere.apply_translation([0, 0, self.height / 2])
        base_tube = trimesh.boolean.union([base_tube, sphere])
        base_tube = base_tube.apply_translation([0, 0, self.height / 2])
        base_tube = base_tube.apply_translation([0, -r0, 0])
        _bend_tube = Cylinder(radius=self.radius / 2, height=self.height, layers=100).shape
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=self.radius / 2)
        sphere.apply_translation([0, 0, self.height / 2])
        _bend_tube = trimesh.boolean.union([_bend_tube, sphere])

        # rotate the cylinder
        rotation_matrix = trimesh.transformations.rotation_matrix(
            angle=self.bend_angle, direction=[1, 0, 0], point=[0, 0, -self.height / 2])
        _bend_tube = _bend_tube.apply_transform(rotation_matrix)  # with direction x= 1, y=0, z=0
        _bend_tube = _bend_tube.apply_translation([0, r0 * np.cos(self.bend_angle), r0 * np.sin(self.bend_angle)])
        # translate the cylinder
        _bend_tube = _bend_tube.apply_translation([0, 0, self.height / 2])  # with direction x= 1, y=0, z=0
        # translate the cylinder to the center
        # _bend_tube = _bend_tube.apply_translation(self.center)
        # compose the bend tube
        torus = trimesh.creation.torus(self.radius + 0.5 * self.radius, 0.5 * self.radius)
        torus = torus.apply_transform(
            trimesh.transformations.rotation_matrix(angle=np.pi / 2, direction=[0, 1, 0], point=[0, 0, 0]))
        if -self.bend_angle < np.pi / 2 and -self.bend_angle > 0:
            box = trimesh.creation.box([2 * self.radius, 2 * self.radius, 2 * self.radius])
            box_2 = box.copy()
            box.apply_translation([0, -self.radius, -self.radius])
            box_2.apply_translation([0, self.radius, -self.radius])
            rotation_matrix_2 = trimesh.transformations.rotation_matrix(
                angle=self.bend_angle, direction=[1, 0, 0], point=[0, 0, 0])
            box_2.apply_transform(rotation_matrix_2)
            corner = trimesh.boolean.intersection([box, torus])
            corner_2 = trimesh.boolean.intersection([box_2, torus])
            _bend_tube = trimesh.boolean.union([base_tube, _bend_tube, corner, corner_2])
        else:
            box = trimesh.creation.box([2 * self.radius, 2 * self.radius, 2 * self.radius])
            box_2 = box.copy()
            box.apply_translation([0, -self.radius, -self.radius])
            box_2.apply_translation([0, self.radius, -self.radius])
            rotation_matrix_2 = trimesh.transformations.rotation_matrix(
                angle=self.bend_angle, direction=[1, 0, 0], point=[0, 0, 0])
            box_2.apply_transform(rotation_matrix_2)
            corner = trimesh.boolean.intersection([box, torus, box_2])
            _bend_tube = trimesh.boolean.union([base_tube, _bend_tube, corner])
        _bend_tube = _bend_tube.apply_transform(self._blender_transformation)
        # filter wiht humprey
        _bend_tube = trimesh.smoothing.filter_mut_dif_laplacian(_bend_tube)
        # _bend_tube = _bend_tube.subdivide()
        _bend_tube = fit_vertices(_bend_tube, 200)
        self.bend_tube = _bend_tube
        print('number of vertices in mesh', len(self.bend_tube.vertices))
        return self.bend_tube

    def scene(self):
        scene = trimesh.Scene(self.bend_tube)
        return scene

    def save(self, root_dir: str, file_name: str = "bend_tube"):
        filepath = os.path.join(root_dir, f"{file_name}.obj")
        self.bend_tube.export(filepath)


def fit_vertices(m, num_vertices):
    print('input mesh has', len(m.vertices), 'vertex and', len(m.faces), 'faces')
    target = num_vertices
    num_faces = 100 + 2 * target
    while len(m.vertices) > target:
        m = m.simplify_quadric_decimation(num_faces)
        num_faces = num_faces - (len(m.vertices) - target)
    print('output mesh has', len(m.vertices), 'vertex and', len(m.faces), 'faces')
    return m


if __name__ == "__main__":
    # create a sphere a plot it
    # sphere = Sphere(radius=1, center=[0,0,0])
    # scene = sphere.scene()
    # png = scene.save_image(resolution=[1920, 1080], visible=True)
    # with open("data/sphere.png", "wb") as f:
    #     f.write(png)

    # save the sphere
    # sphere.save("data")

    # crate a bend tube and plot it
    def create_tube(angle, _file_name):
        bend_tube = BendTube(radius=1, height=3, center=[0, 0, 0], bend_angle=angle)
        # scene = bend_tube.scene()
        # png = scene.save_image(resolution=[1920, 1080], visible=True)
        # with open("data/bend_tube.png", "wb") as f:
        #     f.write(png)
        # save the bend tube
        bend_tube.save("data", _file_name)
        del bend_tube


    # create two folders training and testing with 300 bend tubes each with different angles
    if not os.path.exists("./path/to/data"):
        os.mkdir("./path/to/data")
    if not os.path.exists("./path/to/data/training"):
        os.mkdir("./path/to/data/training")
    if not os.path.exists("./path/to/data/testing"):
        os.mkdir("./path/to/data/testing")
    classes = {'small': 50, 'medium': 50, 'large': 50}
    for i in tqdm.trange(0, 150, desc="generation"):
        index_1_3 = random.randint(1, 3)
        if index_1_3 == 1:
            random_angle = 40 + np.round(10 * np.random.rand(), 3)
            if classes['small'] == 0:
                continue
            classes['small'] -= 1
            class_name = "small"
        elif index_1_3 == 2:
            random_angle = 100 + np.round(10 * np.random.rand(), 3)
            if classes['medium'] == 0:
                continue
            classes['medium'] -= 1
            class_name = "medium"
        else:
            random_angle = 170 + np.round(10 * np.random.rand(), 3)
            if classes['large'] == 0:
                continue
            classes['large'] -= 1
            class_name = "large"
        file_name = os.path.join("training", f"bend_tube_{i}_{class_name}_{str(random_angle).replace('.', 'p')}")
        create_tube(random_angle, file_name)
    # angle = 34.5
    # file_name = os.path.join("testing", f"bend_tube_{0}_{str(angle).replace('.','p')}")
    # create_tube(angle, file_name)
