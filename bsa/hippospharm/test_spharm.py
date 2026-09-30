from unittest import TestCase

import numpy as np

from bsa.hippospharm.surface import SphereSignal
from bsa.hippospharm.surface import Ellipsoid, Surface
from bsa.hippospharm.utils import transform_spherical_to_cartesian, transform_cartesian_to_spherical
import os


class TestSphereHarmonics(TestCase):
    def test_ellipsoid(self):
        # create an ellipsiod
        ellipsoid = Ellipsoid(a=1, b=1, c=3, N=20)
        # assert grid is 20x20
        self.assertEqual(ellipsoid.Phi.shape, (20, 20))
        self.assertEqual(ellipsoid.Theta.shape, (20, 20))
        self.assertEqual(ellipsoid.R.shape, (20, 20))
        # assert grid is 400x1
        self.assertEqual(ellipsoid.phi_vect.shape, (400,))
        self.assertEqual(ellipsoid.theta_vect.shape, (400,))
        self.assertEqual(ellipsoid.r_vect.shape, (400,))

    def test_compute_harmonis_ellipsoid(self):
        ellipsoid = Ellipsoid(a=1, b=1, c=3, N=20)
        # compute harmonics
        harmonics = ellipsoid.get_harmonics()
        # plot harmonics
        print(harmonics)
        harmonics.plot_spectrum()

    def test_harmonics_in_csv_exist(self):
        ellipsoid = Ellipsoid(a=1, b=1, c=3, N=20)
        # compute harmonics
        harmonics = ellipsoid.get_harmonics()
        # save harmonics to csv
        harmonics.save_to_csv('test.csv', './')
        # assert csv exists
        self.assertTrue(os.path.exists('test.csv'))
        # remove csv
        os.remove('test.csv')

    def test_constant_surface(self):
        N = 100
        data = np.ones([N, N])
        surface = Surface(grid=data)
        harmonics = surface.get_harmonics(normalization_method='zero')
        harmonics.plot_spectrum()
        harmonics.plot_spectrum2()
        self.assertEqual(tuple(harmonics.harmonics.shape), (2, N // 2, N // 2))
        # test max harmonic is one
        self.assertAlmostEqual(harmonics.harmonics.max(), 1, 90)

    def test_interpolate(self):
        from bsa.hippospharm.surface import interpolate_to_grid
        from bsa.hippospharm.surface import transform_cartesian_to_spherical
        N = 2000
        # map N points on a cube plane x, y
        x = np.random.randn(N)
        y = np.random.randn(N)
        z = np.zeros(N)
        # transform to spherical coordinates
        r, theta, phi = transform_cartesian_to_spherical(x, y, z)
        # interpolate to grid
        R, Theta, Phi = interpolate_to_grid(r, theta, phi, N=(1000, 1000), visualize=True)

        X = 1 * np.sin(Theta) * np.cos(Phi)
        Y = 1 * np.sin(Theta) * np.sin(Phi)
        Z = 1 * np.cos(Theta)
        # plot
        import matplotlib.pyplot as plt
        # Create 3D plot
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Plot surface with R as colors
        surf = ax.plot_surface(X, Y, Z, facecolors=plt.cm.viridis(R / R.max()), alpha=0.8)

        # # Add colorbar
        # m = plt.cm.ScalarMappable(cmap=plt.cm.viridis)
        # m.set_array(R)
        # plt.colorbar(m)

        # Set labels
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')

        plt.show()

    def test_interpolate_signal_on_sphere(self):
        from bsa.hippospharm.surface import interpolate_to_grid
        from bsa.hippospharm.surface import transform_cartesian_to_spherical
        N = 2000
        # get random points on a sphere
        theta = np.random.rand(N) * np.pi
        phi = np.random.rand(N) * 2 * np.pi
        # r = np.ones(N)
        r = (theta - np.pi / 2) ** 2 + (phi - np.pi) ** 2

        # interpolate to grid
        R, Theta, Phi = interpolate_to_grid(r, theta, phi, N=(1000, 1000), visualize=False)
        # R is x-c**2 + y-c**2 at center
        # R = (Theta - np.pi/2)**2 + (Phi - np.pi)**2

        import matplotlib.pyplot as plt
        plt.figure()
        plt.imshow(R)
        plt.colorbar()
        plt.title('Interpolated signal on sphere')

        # scatter plot original pointwith color r signal
        plt.figure()
        plt.scatter(theta, phi, c=r)
        plt.title('scatter orginial opoitns with color r signal')
        plt.colorbar()

        # Create 3D plot
        X = 1 * np.sin(Theta) * np.cos(Phi)
        Y = 1 * np.sin(Theta) * np.sin(Phi)
        Z = 1 * np.cos(Theta)
        # plot
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Plot surface with R as colors
        surf = ax.plot_surface(X, Y, Z, facecolors=plt.cm.viridis(R / R.max()), alpha=0.8)
        # Set labels
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')

        plt.show()

    def test_interpolate_with_slerp(self):
        from bsa.hippospharm.spherical_interpolation import spherical_interpolation
        from bsa.hippospharm.utils import transform_spherical_to_cartesian
        N = 2000
        # get random points on a sphere
        theta = np.random.rand(N) * np.pi
        phi = np.random.rand(N) * 2 * np.pi
        r = np.ones(N)
        values = (theta - np.pi / 2) ** 2 + (phi - np.pi) ** 2
        x, y, z = transform_spherical_to_cartesian(r, theta, phi)
        points = np.stack([x, y, z], axis=-1)

        # interpolate to grid
        R, Theta, Phi = spherical_interpolation(values, points, dims=(1000, 1000), k_nearest=3)

        import matplotlib.pyplot as plt
        plt.figure()
        plt.imshow(R)
        plt.colorbar()
        plt.title('Interpolated signal on sphere')

        # scatter plot original pointwith color r signal
        plt.figure()
        plt.scatter(theta, phi, c=values)
        plt.title('scatter orginial opoitns with color r signal')
        plt.colorbar()
        # Create 3D plot
        X = 1 * np.sin(Theta) * np.cos(Phi)
        Y = 1 * np.sin(Theta) * np.sin(Phi)
        Z = 1 * np.cos(Theta)
        # plot
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Plot surface with R as colors
        surf = ax.plot_surface(X, Y, Z, facecolors=plt.cm.viridis(R / R.max()), alpha=0.8)
        # Set labels
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Interpolated signal on sphere')
        plt.show()

    def test_sphere_signal(self):
        N = 200
        theta = np.random.rand(N) * np.pi
        phi = np.random.rand(N) * 2 * np.pi
        r = np.ones(N)
        values = (theta - np.pi / 2) ** 2 + (phi - np.pi) ** 2
        x, y, z = transform_spherical_to_cartesian(r, theta, phi)
        points = np.stack([x, y, z], axis=-1)
        s = SphereSignal(values, points, N=100)
        s.plot_sphere_signal()
