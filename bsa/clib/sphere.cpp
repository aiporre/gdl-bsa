#include <igl/writePLY.h>
#include <igl/readOFF.h>

class  Sphere{
public:
    // V and F are public so that they can be accessed from main.cpp
    Eigen::MatrixXd V;
    Eigen::MatrixXi F; 

    // constructor
    Sphere(double radius) {
        // load the OFF file
        loadOFF("sphere.off");

        // scale the vertices
        V *= radius;
    }

    void saveAsPLY(const std::string& filename) {
        igl::writePLY(filename, V, F);
    }
private:
    // read the OFF file and load the vertices and faces into V and F
    void loadOFF(const std::string& filename) {
        igl::readOFF(filename, V, F);

    }
};
