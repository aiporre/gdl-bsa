#ifndef SPHERE_HPP
#define SPHERE_HPP
// define the sphere class
class Sphere {
public:
    // V and F are public so that they can be accessed from main.cpp
    Eigen::MatrixXd V;
    Eigen::MatrixXi F; 

    // constructor
    Sphere(double radius);

    void saveAsPLY(const std::string& filename);

private:
    // read the OFF file and load the vertices and faces into V and F
    void loadOFF(const std::string& filename);
};
#endif // 
