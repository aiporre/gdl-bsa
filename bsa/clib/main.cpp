#include <iostream>
#include "sphere.cpp"
#include <igl/opengl/glfw/Viewer.h>

int main(int argc, char** argv) {
    // Create a sphere
    Sphere sphere(1.0);

    // Launch the viewer
    igl::viewer::Viewer viewer;
    viewer.data().set_mesh(sphere.V, sphere.F);
    viewer.launch();

    return 0;
}
